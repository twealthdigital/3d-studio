"""Convert the stored GLB into the download formats."""
import io
import zipfile
from pathlib import Path

import trimesh

FORMATS = {"glb": "glb", "gltf": "zip", "obj": "zip", "stl": "stl"}


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def export(glb: Path, fmt: str) -> tuple[bytes, str]:
    if fmt == "glb":
        return glb.read_bytes(), "model.glb"
    scene = trimesh.load(glb, force="scene", process=False)
    mesh = scene.to_geometry()
    if fmt == "stl":
        return mesh.export(file_type="stl"), "model.stl"
    if fmt == "gltf":
        return _zip(trimesh.exchange.gltf.export_gltf(scene, include_normals=True)), "model_gltf.zip"
    if fmt == "obj":
        text, assets = trimesh.exchange.obj.export_obj(
            mesh, include_texture=True, return_texture=True, mtl_name="model.mtl")
        return _zip({"model.obj": text, **assets}), "model_obj.zip"
    raise ValueError("Unknown format")
