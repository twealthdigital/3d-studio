# 3D Studio

Image to 3D web app: upload, generate, preview, download.

## Status

| Part | State |
|---|---|
| Upload, viewer, styles, lights, views | Working |
| API, jobs, validation, texture baking, GLB/GLTF/OBJ/STL export | Working, tested with a test stub engine |
| TripoSR baseline engine | Written, not yet run with real weights |
| Our own model and training code | Written, smoke tested only, **no trained weights** |
| Multiple images | Upload works. Only our model can combine views, so it needs training first |
| PBR | Colour texture only. Roughness and metalness are fixed defaults |

Full colour comes from TripoSR vertex colours, so fine detail is limited.

## Run on your PC (website only, no AI)

    python -m venv .venv
    source .venv/Scripts/activate
    pip install -r requirements-dev.txt
    uvicorn backend.app.main:app --reload

Open http://localhost:8000. Use "Open a GLB file" to try the viewer.

## Put it online with a GPU (Modal)

    pip install modal
    modal setup
    modal secret create studio3d APP_ACCESS_KEY=choose_a_long_secret
    modal deploy deploy/modal_app.py

Modal prints your web address. The first run is slow because it downloads model weights.
Set a spending limit in the Modal dashboard. Anyone with your access key can use your credit.

## Push to GitHub

    git init
    git add .
    git commit -m "Initial 3D studio"
    git branch -M main
    git remote add origin https://github.com/twealthdigital/YOUR_REPO.git
    git push -u origin main

## Train our own model

    python -m ai.prepare --meshes my_meshes --out dataset
    python -m ai.train --data dataset --version v0.1 --epochs 100
    python -m ai.evaluate --data dataset --checkpoint weights/v0.1_best.pt

Then set ENGINE=own and OWN_CHECKPOINT=weights/v0.1_best.pt. Meshes must be watertight
and licensed for your use. Start with one category, for example chairs.
This small network is a starting point and will not match TripoSR without much more work.

## Not done yet

* Real model run and quality check
* Camera position estimation. Our model assumes photos are taken in order, evenly spaced around the object
* Material estimation
* GPU speed tuning
# 3d-studio
