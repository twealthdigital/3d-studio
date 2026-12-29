"""Deploy the website and the AI on a cloud GPU: modal deploy deploy/modal_app.py"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
skip = ["**/__pycache__", "**/*.pyc"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.4.1", "numpy<2", "setuptools", "wheel")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install_from_requirements(str(ROOT / "requirements-ai.txt"))
    .run_commands("git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR /opt/TripoSR")
    .env({"PYTHONPATH": "/opt/TripoSR:/app", "DATA_DIR": "/data",
          "HF_HOME": "/data/hf", "U2NET_HOME": "/data/u2net"})
)
if modal.is_local():
    for folder in ("backend", "frontend", "ai"):
        image = image.add_local_dir(ROOT / folder, f"/app/{folder}", ignore=skip)

app = modal.App("studio3d", image=image)
data = modal.Volume.from_name("studio3d-data", create_if_missing=True)


@app.function(gpu="T4", volumes={"/data": data}, max_containers=1, scaledown_window=120,
              timeout=900, secrets=[modal.Secret.from_name("studio3d")])
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from backend.app.main import app as fastapi_app
    return fastapi_app
