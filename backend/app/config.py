import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
JOBS_DIR = DATA_DIR / "jobs"
FRONTEND_DIR = ROOT / "frontend"

ACCESS_KEY = os.getenv("APP_ACCESS_KEY", "")
ENGINE = os.getenv("ENGINE", "triposr")          # "triposr" or "own"
OWN_CHECKPOINT = os.getenv("OWN_CHECKPOINT", "")
MESH_RESOLUTION = int(os.getenv("MESH_RESOLUTION", "256"))
TEXTURE_SIZE = int(os.getenv("TEXTURE_SIZE", "1024"))

MAX_IMAGES = 8
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
MAX_QUEUED = 5
