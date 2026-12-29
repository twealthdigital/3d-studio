"""The stub engine here exists only for tests. The app itself never uses it."""
import io
import time
import zipfile

import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import config, jobs
from backend.app.engines.base import Engine
from backend.app.main import app


class Stub(Engine):
    name = "test stub"

    def generate(self, images):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        mesh.visual.vertex_colors = [200, 40, 40, 255]
        return mesh


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path)
    with TestClient(app) as c:
        yield c


def png():
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((40, 40, 160, 160), fill=(200, 40, 40, 255))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def submit(client):
    r = client.post("/api/jobs", files=[("files", ("a.png", png(), "image/png"))])
    assert r.status_code == 202
    for _ in range(200):
        job = client.get(f"/api/jobs/{r.json()['id']}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("timeout")


def test_full_pipeline_and_every_export(client, monkeypatch):
    monkeypatch.setattr(jobs, "get_engine", lambda: Stub())
    job = submit(client)
    assert job["status"] == "done", job["error"]
    base = f"/api/jobs/{job['id']}/download"
    glb = trimesh.load(io.BytesIO(client.get(f"{base}/glb").content), file_type="glb", force="mesh")
    assert glb.visual.kind == "texture"
    stl = trimesh.load(io.BytesIO(client.get(f"{base}/stl").content), file_type="stl")
    assert len(stl.faces) == job["stats"]["faces"]
    obj = zipfile.ZipFile(io.BytesIO(client.get(f"{base}/obj").content)).namelist()
    assert "model.obj" in obj and "model.mtl" in obj and any(n.endswith(".png") for n in obj)
    gltf = zipfile.ZipFile(io.BytesIO(client.get(f"{base}/gltf").content)).namelist()
    assert any(n.endswith(".gltf") for n in gltf)


def test_bad_upload_is_rejected(client):
    r = client.post("/api/jobs", files=[("files", ("a.png", b"nope", "image/png"))])
    assert r.status_code == 400


def test_missing_model_fails_honestly(client, monkeypatch):
    monkeypatch.setattr(config, "ENGINE", "own")
    monkeypatch.setattr(config, "OWN_CHECKPOINT", "")
    job = submit(client)
    assert job["status"] == "failed" and "no trained weights" in job["error"]


def test_access_key(client, monkeypatch):
    monkeypatch.setattr(config, "ACCESS_KEY", "secret")
    assert client.get("/api/jobs/abc").status_code == 401
    assert client.get("/api/jobs/abc", headers={"X-Access-Key": "secret"}).status_code == 404
