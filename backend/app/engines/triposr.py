"""Open source baseline (TripoSR, MIT licence). This is NOT our own model."""
import numpy as np

from .. import config
from ..preprocess import on_grey
from .base import Engine, EngineUnavailable


class TripoSREngine(Engine):
    name = "TripoSR (open source baseline)"

    def __init__(self):
        try:
            import torch
            from tsr.system import TSR
        except ImportError as exc:
            raise EngineUnavailable(
                f"TripoSR is not installed on this server ({exc.name}). See README, AI setup.")
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = TSR.from_pretrained("stabilityai/TripoSR",
                                         config_name="config.yaml", weight_name="model.ckpt")
        self.model.renderer.set_chunk_size(8192)
        self.model.to(self.device)

    def generate(self, images):
        with self.torch.no_grad():
            codes = self.model([on_grey(images[0])], device=self.device)
            mesh = self.model.extract_mesh(codes, True, resolution=config.MESH_RESOLUTION)[0]
        # TripoSR is Z up and faces +X; rotate to Y up, facing +Z
        v = np.asarray(mesh.vertices)
        mesh.vertices = np.stack([v[:, 1], v[:, 2], v[:, 0]], axis=1)
        return mesh
