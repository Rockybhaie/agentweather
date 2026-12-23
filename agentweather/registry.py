"""Model-registry access layer (Hopsworks Model Registry or a local folder).

One registry model per forecast metric (`agentweather_<metric>`). A new version
is registered **only** when the training pipeline's challenger beats the
current champion on the same validation window, so the latest version of each
model is always the champion.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import config
from .utils import log

_REGISTRY = None


def model_name(metric: str) -> str:
    return f"agentweather_{metric}"


class LocalRegistry:
    backend = "local"

    def __init__(self, root: Path = config.LOCAL_REGISTRY_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def versions(self, name: str) -> list[int]:
        d = self.root / name
        if not d.exists():
            return []
        return sorted(int(p.name[1:]) for p in d.iterdir() if p.is_dir() and p.name.startswith("v"))

    def get_champion(self, name: str):
        """-> (version, local_dir, meta) or None"""
        versions = self.versions(name)
        if not versions:
            return None
        v = versions[-1]
        path = self.root / name / f"v{v}"
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        return v, path, meta

    def register(self, name: str, local_dir: Path, metrics: dict, description: str) -> int:
        v = (self.versions(name) or [0])[-1] + 1
        dst = self.root / name / f"v{v}"
        shutil.copytree(local_dir, dst)
        log.info("Registered %s v%d (local) %s", name, v, metrics)
        return v


class HopsworksRegistry:
    backend = "hopsworks"

    def __init__(self, project=None):
        if project is None:
            from .store import get_store

            store = get_store()
            project = getattr(store, "project", None)
            if project is None:
                import hopsworks

                project = hopsworks.login(api_key_value=config.HOPSWORKS_API_KEY,
                                          **({"project": config.HOPSWORKS_PROJECT} if config.HOPSWORKS_PROJECT else {}),
                                          **({"host": config.HOPSWORKS_HOST} if config.HOPSWORKS_HOST else {}))
        self.mr = project.get_model_registry()
        self._cache: dict[str, tuple] = {}

    def _models(self, name: str):
        try:
            return self.mr.get_models(name) or []
        except Exception:
            return []

    def get_champion(self, name: str):
        if name in self._cache:
            return self._cache[name]
        models = self._models(name)
        if not models:
            return None
        model = max(models, key=lambda m: m.version)
        target = config.MODEL_CACHE_DIR / name / f"v{model.version}"
        if not (target / "meta.json").exists():
            target.mkdir(parents=True, exist_ok=True)
            downloaded = Path(model.download())
            for item in downloaded.iterdir():
                dst = target / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dst)
        meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
        self._cache[name] = (model.version, target, meta)
        return self._cache[name]

    def register(self, name: str, local_dir: Path, metrics: dict, description: str) -> int:
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        model = self.mr.python.create_model(name=name, metrics=clean, description=description[:250])
        model.save(str(local_dir))
        self._cache.pop(name, None)
        log.info("Registered %s v%s in Hopsworks %s", name, model.version, clean)
        return int(model.version)


def get_registry():
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = HopsworksRegistry() if config.STORE_BACKEND == "hopsworks" else LocalRegistry()
    return _REGISTRY


def reset_registry() -> None:
    global _REGISTRY
    _REGISTRY = None
