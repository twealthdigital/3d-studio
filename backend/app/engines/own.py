"""Our own model. It only runs when a trained checkpoint is provided."""
from pathlib import Path

from .. import config
from .base import Engine, EngineUnavailable


class OwnEngine(Engine):
    multi_view = True

    def __init__(self):
        path = Path(config.OWN_CHECKPOINT)
        if not config.OWN_CHECKPOINT or not path.is_file():
            raise EngineUnavailable("Our model has no trained weights yet. Set OWN_CHECKPOINT "
                                    "after training, or use ENGINE=triposr.")
        try:
            import torch
            from ai.model import load_checkpoint
        except ImportError as exc:
            raise EngineUnavailable(f"AI dependencies are missing ({exc.name})")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, meta = load_checkpoint(path, self.device)
        self.name = f"Own model {meta.get('version', path.stem)}"

    def generate(self, images):
        from ai.model import images_to_tensor, reconstruct
        views = images_to_tensor(images, self.model.image_size).to(self.device)
        return reconstruct(self.model, views, resolution=min(config.MESH_RESOLUTION, 160))
