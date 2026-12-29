"""Turn a folder of 3D models into training samples.

Usage: python -m ai.prepare --meshes my_meshes --out dataset
Only use models whose licence allows training. Meshes must be watertight.
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from backend.app.preprocess import frame_object
from .model import BOUND

VIEW = 0.75  # half width of the render, wide enough for any rotation


def normalise(mesh):
    mesh.apply_translation(-mesh.bounds.mean(0))
    mesh.apply_scale(1.0 / max(mesh.extents))
    return mesh


def vertex_colors(mesh):
    visual = mesh.visual
    if visual.kind == "texture":
        visual = visual.to_color()
    return np.asarray(visual.vertex_colors, np.float32)[:, :3]


def render(points, colors, shade, azimuth, size):
    """Orthographic render of a dense surface sample with a depth buffer."""
    c, s = np.cos(azimuth), np.sin(azimuth)
    rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    p, n = points @ rot.T, shade @ rot.T
    x = ((p[:, 0] / (2 * VIEW) + 0.5) * (size - 1)).astype(int)
    y = ((0.5 - p[:, 1] / (2 * VIEW)) * (size - 1)).astype(int)
    order = np.argsort(p[:, 2])  # far first, near overwrites
    light = 0.4 + 0.6 * np.clip(n @ np.array([0.3, 0.5, 0.8]), 0, 1)
    img = np.zeros((size, size, 4), np.uint8)
    img[y[order], x[order], :3] = (colors * light[:, None])[order].clip(0, 255)
    img[y[order], x[order], 3] = 255
    # same framing as uploaded photos get in the app
    return frame_object(Image.fromarray(img, "RGBA"), size=size)


def process(path, out, views=8, size=128, points=50000):
    mesh = normalise(trimesh.load(path, force="mesh"))
    if not mesh.is_watertight:
        return False
    surface, face = trimesh.sample.sample_surface(mesh, size * size * 48)
    tris = mesh.faces[face]
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face], surface)
    colors = (vertex_colors(mesh)[tris] * bary[..., None]).sum(1)
    normals = mesh.face_normals[face]
    out.mkdir(parents=True, exist_ok=True)
    for i in range(views):
        render(surface, colors, normals, 2 * np.pi * i / views, size).save(out / f"view_{i}.png")
    near = surface[np.random.choice(len(surface), points // 2)]
    near = near + np.random.normal(0, 0.02, near.shape)
    uniform = np.random.uniform(-BOUND, BOUND, (points - len(near), 3))
    query = np.concatenate([near, uniform]).astype(np.float32)
    occupancy = mesh.contains(query)
    pick = np.random.choice(len(surface), points // 2)
    np.savez_compressed(out / "points.npz", query=query, occupancy=occupancy,
                        surface=surface[pick].astype(np.float32),
                        color=(colors[pick] / 255).astype(np.float32))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    files = [f for f in sorted(args.meshes.rglob("*"))
             if f.suffix.lower() in {".glb", ".obj", ".ply", ".stl"}]
    done = 0
    for i, f in enumerate(files):
        try:
            done += process(f, args.out / f"{i:06d}")
        except Exception as exc:
            print(f"skipped {f.name}: {exc}")
    print(f"prepared {done} of {len(files)} meshes")


if __name__ == "__main__":
    main()
