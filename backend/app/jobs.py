"""One worker thread runs generation jobs; state is saved to disk."""
import json
import logging
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import config, preprocess, texture
from .engines import EngineUnavailable, get_engine

log = logging.getLogger("jobs")
pool = ThreadPoolExecutor(max_workers=1)
ACTIVE = {"queued", "preprocessing", "reconstructing", "texturing"}


def job_dir(job_id: str):
    return config.JOBS_DIR / uuid.UUID(job_id).hex


def read(job_id: str) -> dict | None:
    try:
        return json.loads((job_dir(job_id) / "job.json").read_text())
    except (ValueError, FileNotFoundError):
        return None


def write(job: dict):
    folder = job_dir(job["id"])
    tmp = folder / "job.tmp"
    tmp.write_text(json.dumps(job))
    tmp.replace(folder / "job.json")


def recover():
    """Jobs cut off by a restart must not stay 'running' forever."""
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    for f in config.JOBS_DIR.glob("*/job.json"):
        job = json.loads(f.read_text())
        if job["status"] in ACTIVE:
            write({**job, "status": "failed", "error": "The server restarted. Please try again."})


def active_count() -> int:
    return sum(json.loads(f.read_text())["status"] in ACTIVE
               for f in config.JOBS_DIR.glob("*/job.json"))


def create(images) -> dict:
    job = {"id": uuid.uuid4().hex, "status": "queued", "images": len(images),
           "error": None, "warnings": [], "engine": None, "stats": None}
    folder = job_dir(job["id"])
    folder.mkdir(parents=True)
    for i, img in enumerate(images):
        img.save(folder / f"input_{i}.png")
    write(job)
    pool.submit(run, job["id"])
    return job


def run(job_id: str):
    from PIL import Image
    job, folder = read(job_id), job_dir(job_id)

    def step(status):
        job["status"] = status
        write(job)

    try:
        step("preprocessing")
        engine = get_engine()
        job["engine"] = engine.name
        views = [preprocess.prepare(Image.open(folder / f"input_{i}.png").convert("RGBA"))
                 for i in range(job["images"])]
        if len(views) > 1 and not engine.multi_view:
            job["warnings"].append("This engine uses only the first image. "
                                   "Multi view needs our trained model.")
        step("reconstructing")
        mesh = texture.clean(engine.generate(views))
        step("texturing")
        textured = texture.bake(mesh, config.TEXTURE_SIZE)
        textured.export(folder / "model.glb", include_normals=True)
        job["stats"] = {"vertices": len(mesh.vertices), "faces": len(mesh.faces),
                        "watertight": bool(mesh.is_watertight)}
        step("done")
    except (EngineUnavailable, preprocess.ImageError) as exc:
        job["error"] = str(exc)
        step("failed")
    except Exception:
        log.exception("job %s failed", job_id)
        job["error"] = "Generation failed. Check the server logs."
        step("failed")


def delete(job_id: str):
    shutil.rmtree(job_dir(job_id), ignore_errors=True)
