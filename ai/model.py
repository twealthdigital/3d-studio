"""Our own model: image encoder + implicit occupancy and colour decoder.

One or many views go in. Each view is encoded together with its camera angle and the
features are averaged, so several photos describe one object.
Untrained weights produce noise. Train before using it.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

BOUND = 0.55  # objects live inside [-BOUND, BOUND]^3


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1), nn.GroupNorm(8, cout), nn.SiLU(),
                                 nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class ReconstructionNet(nn.Module):
    def __init__(self, width=64, latent=512, hidden=256, image_size=128):
        super().__init__()
        self.args = dict(width=width, latent=latent, hidden=hidden, image_size=image_size)
        self.image_size = image_size
        chans = [4, width, width * 2, width * 4, width * 8]
        self.encoder = nn.Sequential(*[Block(a, b) for a, b in zip(chans, chans[1:])],
                                     nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                     nn.Linear(width * 8 * 16, latent))
        self.camera = nn.Sequential(nn.Linear(2, latent), nn.SiLU(), nn.Linear(latent, latent))
        self.register_buffer("freqs", 2.0 ** torch.arange(6) * math.pi)
        layers, size = [], latent + 3 + 36
        for _ in range(4):
            layers += [nn.Linear(size, hidden), nn.SiLU()]
            size = hidden
        self.decoder = nn.Sequential(*layers, nn.Linear(hidden, 4))

    def encode(self, views, azimuth=None):
        """views: (B, V, 4, H, W). azimuth in radians: (B, V)."""
        b, v = views.shape[:2]
        if azimuth is None:
            azimuth = torch.arange(v, device=views.device).float().repeat(b, 1) * (2 * math.pi / v)
        feat = self.encoder(views.flatten(0, 1)).view(b, v, -1)
        cam = self.camera(torch.stack([azimuth.sin(), azimuth.cos()], -1))
        return (feat + cam).mean(1)

    def decode(self, latent, points):
        """points (B, N, 3) -> occupancy logits (B, N) and RGB in 0..1 (B, N, 3)."""
        ang = points.unsqueeze(-1) * self.freqs
        enc = torch.cat([points, ang.sin().flatten(-2), ang.cos().flatten(-2)], -1)
        z = latent.unsqueeze(1).expand(-1, points.shape[1], -1)
        out = self.decoder(torch.cat([z, enc], -1))
        return out[..., 0], out[..., 1:].sigmoid()


def images_to_tensor(images, size):
    arr = np.stack([np.asarray(i.convert("RGBA").resize((size, size)), np.float32) / 255
                    for i in images])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0)


@torch.no_grad()
def reconstruct(model, views, resolution=128):
    import trimesh
    from skimage.measure import marching_cubes
    model.eval()
    latent = model.encode(views)
    axis = torch.linspace(-BOUND, BOUND, resolution, device=views.device)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).view(-1, 3)
    occ = torch.cat([model.decode(latent, c[None])[0][0] for c in grid.split(32768)])
    volume = np.pad(occ.view(resolution, resolution, resolution).cpu().numpy(), 1,
                    constant_values=-10.0)
    if volume.max() <= 0:
        raise ValueError("The model found no surface. It needs more training.")
    verts, faces, _, _ = marching_cubes(volume, 0.0, gradient_direction="ascent")
    verts = (verts - 1) / (resolution - 1) * 2 * BOUND - BOUND
    pts = torch.tensor(verts.copy(), dtype=torch.float32, device=views.device)
    rgb = torch.cat([model.decode(latent, c[None])[1][0] for c in pts.split(32768)])
    mesh = trimesh.Trimesh(verts, faces, vertex_colors=(rgb.cpu().numpy() * 255).astype(np.uint8))
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def save_checkpoint(path, model, **meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"args": model.args, "state": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    model = ReconstructionNet(**data["args"])
    model.load_state_dict(data["state"])
    return model.to(device).eval(), data["meta"]
