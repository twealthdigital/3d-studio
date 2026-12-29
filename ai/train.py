"""Train our model.

python -m ai.train --data dataset --out weights --version v0.1 --epochs 100
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import ReconstructionNet, images_to_tensor, load_checkpoint, save_checkpoint


class Objects(Dataset):
    def __init__(self, folders, image_size, points=2048, max_views=4):
        self.folders, self.size, self.points, self.max_views = folders, image_size, points, max_views

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, i):
        folder = self.folders[i]
        total = len(list(folder.glob("view_*.png")))
        first = random.randrange(total)
        views = [(first + k * total // self.max_views) % total for k in range(self.max_views)]
        images = images_to_tensor([Image.open(folder / f"view_{v}.png") for v in views],
                                  self.size)[0]
        data = np.load(folder / "points.npz")
        q = np.random.choice(len(data["query"]), self.points)
        s = np.random.choice(len(data["surface"]), self.points)
        # the first view defines "front", so rotate the targets to match it
        angle = 2 * np.pi * first / total
        c, sn = np.cos(angle), np.sin(angle)
        rot = np.array([[c, 0, -sn], [0, 1, 0], [sn, 0, c]], np.float32)
        azimuth = torch.tensor([2 * np.pi * ((v - first) % total) / total for v in views],
                               dtype=torch.float32)
        return (images, azimuth, torch.from_numpy(data["query"][q] @ rot.T),
                torch.from_numpy(data["occupancy"][q]).float(),
                torch.from_numpy(data["surface"][s] @ rot.T), torch.from_numpy(data["color"][s]))


def run_batch(model, batch, device):
    images, azimuth, query, occ, surface, color = [t.to(device) for t in batch]
    latent = model.encode(images, azimuth)
    logits = model.decode(latent, query)[0]
    loss = F.binary_cross_entropy_with_logits(logits, occ) \
        + F.l1_loss(model.decode(latent, surface)[1], color)
    pred, truth = logits > 0, occ > 0.5
    iou = ((pred & truth).sum(1).float() / (pred | truth).sum(1).clamp(min=1)).mean()
    return loss, iou.item()


def split(data: Path):
    folders = sorted(p.parent for p in data.glob("*/points.npz"))
    if not folders:
        raise SystemExit("No samples found. Run ai.prepare first.")
    val = folders[::10] if len(folders) > 10 else folders[:1]
    return [f for f in folders if f not in val] or folders, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("weights"))
    ap.add_argument("--version", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (load_checkpoint(args.resume, device)[0] if args.resume else
             ReconstructionNet(width=args.width, image_size=args.image_size).to(device))
    train_set, val_set = split(args.data)
    train = DataLoader(Objects(train_set, model.image_size), args.batch, shuffle=True)
    val = DataLoader(Objects(val_set, model.image_size), args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in train:
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss, _ = run_batch(model, batch, device)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            iou = float(np.mean([run_batch(model, b, device)[1] for b in val]))
        print(f"epoch {epoch} loss {total / len(train):.4f} val_iou {iou:.3f}", flush=True)
        meta = dict(version=args.version, epoch=epoch, val_iou=iou)
        save_checkpoint(args.out / f"{args.version}_last.pt", model, **meta)
        if iou > best:
            best = iou
            save_checkpoint(args.out / f"{args.version}_best.pt", model, **meta)


if __name__ == "__main__":
    main()
