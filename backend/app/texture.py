"""Mesh cleanup and baking of vertex colours into a UV texture with a PBR material."""
import numpy as np
import trimesh
import xatlas
from PIL import Image
from scipy import ndimage
from trimesh.visual.material import PBRMaterial


def clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Drop tiny floating pieces, centre the object and stand it on the ground."""
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        biggest = max(len(p.faces) for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if len(p.faces) >= biggest * 0.02])
    if len(mesh.faces) == 0:
        raise ValueError("The model produced an empty mesh")
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    mesh.apply_scale(1.0 / max(mesh.extents))
    return mesh


def bake(mesh: trimesh.Trimesh, size: int = 1024) -> trimesh.Trimesh:
    colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)[:, :3]
    atlas = xatlas.Atlas()
    atlas.add_mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = 2
    atlas.generate(pack_options=pack)
    vmap, faces, uvs = atlas[0]
    pixels = uvs * (size - 1)
    image = np.zeros((size, size, 3), np.float32)
    filled = np.zeros((size, size), bool)
    vcol = colors[vmap]
    for tri in faces:
        p = pixels[tri]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = p
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        w = np.stack([w0, w1, 1 - w0 - w1], -1)
        inside = (w >= -0.02).all(-1)
        yy, xx = ys[inside].clip(0, size - 1), xs[inside].clip(0, size - 1)
        image[yy, xx] = w[inside] @ vcol[tri]
        filled[yy, xx] = True
    # bleed colours outward so seams do not show black
    _, near = ndimage.distance_transform_edt(~filled, return_indices=True)
    image = image[near[0], near[1]]
    texture = Image.fromarray(image[::-1].clip(0, 255).astype(np.uint8))
    material = PBRMaterial(baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=0.8)
    out = trimesh.Trimesh(vertices=mesh.vertices[vmap], faces=faces, process=False,
                          vertex_normals=mesh.vertex_normals[vmap])
    out.visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    return out
