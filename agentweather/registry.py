"""Model-registry access layer (Hugging Face Hub model repo, Hopsworks Model
Registry, or a local folder).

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


class HuggingFaceRegistry:
    """Model registry on a Hugging Face Hub model repo.

    Layout: ``<model name>/v<version>/`` holds the saved model and its
    meta.json; ``registry.json`` indexes every version with its validation
    metrics and description, and the repo README (model card) shows the current
    champions. A version is added only by register(), which the training
    pipeline calls only when the challenger beats the champion, so the latest
    version is always the champion.
    """

    backend = "huggingface"
    INDEX = "registry.json"

    def __init__(self, repo=None):
        if repo is None:
            from .hub import HubRepo, resolve_repo_id

            repo_id = resolve_repo_id(config.HF_MODEL_REPO, "agentweather-model-registry", config.HF_TOKEN)
            repo = HubRepo(repo_id, "model", token=config.HF_TOKEN, private=config.HF_PRIVATE)
        self.repo = repo
        self._cache: dict[str, tuple] = {}

    def versions(self, name: str, files: list[str] | None = None) -> list[int]:
        if files is None:
            _, files = self.repo.snapshot()
        found = set()
        for f in files:
            parts = f.split("/")
            if len(parts) >= 3 and parts[0] == name and parts[1].startswith("v") and parts[1][1:].isdigit():
                found.add(int(parts[1][1:]))
        return sorted(found)

    def get_champion(self, name: str):
        if name in self._cache:
            return self._cache[name]
        sha, files = self.repo.snapshot()
        versions = self.versions(name, files)
        if not versions:
            return None
        v = versions[-1]
        path = self.repo.download_folder(f"{name}/v{v}", config.MODEL_CACHE_DIR / "hub", sha)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        self._cache[name] = (v, path, meta)
        return self._cache[name]

    def _index(self, sha, files) -> dict:
        if self.INDEX not in files:
            return {}
        return json.loads(Path(self.repo.download(self.INDEX, sha)).read_text(encoding="utf-8"))

    def register(self, name: str, local_dir: Path, metrics: dict, description: str) -> int:
        from datetime import datetime, timezone

        from .hub import CommitConflict

        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        local_dir = Path(local_dir)
        for attempt in range(1, 6):
            sha, files = self.repo.snapshot(max_age_s=0)
            v = (self.versions(name, files) or [0])[-1] + 1
            index = self._index(sha, files)
            index.setdefault(name, []).append({
                "version": v, "metrics": clean, "description": description,
                "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            payload = {f"{name}/v{v}/{f.relative_to(local_dir).as_posix()}": f
                       for f in local_dir.rglob("*") if f.is_file()}
            payload[self.INDEX] = json.dumps(index, indent=2).encode("utf-8")
            payload["README.md"] = _model_card(index, self.repo.repo_id).encode("utf-8")
            try:
                self.repo.commit(payload, f"Register {name} v{v}", parent=sha)
            except CommitConflict:
                log.warning("Model registry moved on while registering %s (attempt %d); retrying", name, attempt)
                continue
            self._cache.pop(name, None)
            log.info("Registered %s v%d on Hugging Face %s", name, v, clean)
            return v
        raise RuntimeError(f"Could not register {name} in {self.repo.repo_id}")


def _model_card(index: dict, repo_id: str) -> str:
    lines = [
        "---", "tags:", "- weather-forecasting", "- air-quality", "- time-series", "---", "",
        "# AgentWeather model registry", "",
        "One model per forecast metric (24 h ahead). A new version is registered only when it beats the "
        "current champion on the same validation window, so the latest version is the champion.", "",
        "| Model | Champion version | Model type | Validation RMSE | Naive RMSE | MAE | R² | Registered |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in sorted(index):
        last = index[name][-1]
        m = last["metrics"]
        words = (last.get("description") or "").split()
        model_type = words[1] if len(words) > 1 else ""
        fmt = lambda k: f"{m[k]:.4g}" if k in m else "-"  # noqa: E731
        lines.append(f"| {name} | v{last['version']} | {model_type} | {fmt('val_rmse')} | {fmt('naive_rmse')} "
                     f"| {fmt('val_mae')} | {fmt('val_r2')} | {last['registered_at'][:16]} |")
    lines += ["", f"Full version history with metrics: `registry.json` in `{repo_id}`.", ""]
    return "\n".join(lines)


class HopsworksRegistry:
    backend = "hopsworks"

    def __init__(self, project=None):
        if project is None:
            from .store import get_store

            store = get_store()
            project = getattr(store, "project", None)
            if project is None:
                import hopsworks

                project = hopsworks.login(**config.hopsworks_login_kwargs())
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
        if config.STORE_BACKEND == "huggingface":
            _REGISTRY = HuggingFaceRegistry()
        elif config.STORE_BACKEND == "hopsworks":
            _REGISTRY = HopsworksRegistry()
        else:
            _REGISTRY = LocalRegistry()
    return _REGISTRY


def reset_registry() -> None:
    global _REGISTRY
    _REGISTRY = None
