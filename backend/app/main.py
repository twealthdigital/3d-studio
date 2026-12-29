import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.staticfiles import StaticFiles

from . import config, exporters, jobs, preprocess


@asynccontextmanager
async def lifespan(_):
    jobs.recover()
    yield


app = FastAPI(title="3D Studio", lifespan=lifespan)


def auth(x_access_key: str = Header("")):
    if config.ACCESS_KEY and not hmac.compare_digest(
            x_access_key.encode(), config.ACCESS_KEY.encode()):
        raise HTTPException(401, "Wrong or missing access key")


def find(job_id: str) -> dict:
    job = jobs.read(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/api/health")
def health():
    return {"ok": True, "engine": config.ENGINE}


@app.post("/api/jobs", status_code=202, dependencies=[Depends(auth)])
def create_job(files: list[UploadFile] = File(...)):
    if len(files) > config.MAX_IMAGES:
        raise HTTPException(400, f"Upload at most {config.MAX_IMAGES} images")
    if jobs.active_count() >= config.MAX_QUEUED:
        raise HTTPException(429, "The queue is full. Try again shortly.")
    try:
        images = [preprocess.validate(f.file.read(config.MAX_FILE_BYTES + 1),
                                      f.filename or "image") for f in files]
    except preprocess.ImageError as exc:
        raise HTTPException(400, str(exc))
    return jobs.create(images)


@app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
def get_job(job_id: str):
    return find(job_id)


@app.get("/api/jobs/{job_id}/download/{fmt}", dependencies=[Depends(auth)])
def download(job_id: str, fmt: str):
    if fmt not in exporters.FORMATS:
        raise HTTPException(400, "Format must be glb, gltf, obj or stl")
    if find(job_id)["status"] != "done":
        raise HTTPException(409, "The model is not ready")
    data, name = exporters.export(jobs.job_dir(job_id) / "model.glb", fmt)
    return Response(data, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
