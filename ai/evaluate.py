"""python -m ai.evaluate --data test_dataset --checkpoint weights/v0.1_best.pt"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import load_checkpoint
from .train import Objects, run_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_checkpoint(args.checkpoint, device)
    folders = sorted(p.parent for p in args.data.glob("*/points.npz"))
    with torch.no_grad():
        scores = [run_batch(model, b, device)[1]
                  for b in DataLoader(Objects(folders, model.image_size), 1)]
    print(f"{meta.get('version')}: mean IoU {np.mean(scores):.3f} on {len(folders)} objects")


if __name__ == "__main__":
    main()
