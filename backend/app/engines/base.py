from abc import ABC, abstractmethod

import trimesh
from PIL import Image


class EngineUnavailable(RuntimeError):
    """Raised when a model cannot run. The job fails; nothing is faked."""


class Engine(ABC):
    name: str
    multi_view: bool = False

    @abstractmethod
    def generate(self, images: list[Image.Image]) -> trimesh.Trimesh:
        """RGBA cut outs in, mesh with vertex colours (Y up, front facing +Z) out."""
