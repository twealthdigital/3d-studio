from .. import config
from .base import Engine, EngineUnavailable

_cache: dict[str, Engine] = {}


def get_engine() -> Engine:
    name = config.ENGINE
    if name not in _cache:
        if name == "triposr":
            from .triposr import TripoSREngine
            _cache[name] = TripoSREngine()
        elif name == "own":
            from .own import OwnEngine
            _cache[name] = OwnEngine()
        else:
            raise EngineUnavailable(f"Unknown engine '{name}'")
    return _cache[name]
