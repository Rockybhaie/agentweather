"""Feature-store access layer.

`get_store()` returns, in order of preference:

* HuggingFaceStore - a Hugging Face Hub dataset repo used as the feature store
  (HF_TOKEN set). Works from GitHub Actions and Streamlit Cloud over HTTPS.
* HopsworksStore - Hopsworks Feature Store (HOPSWORKS_API_KEY set).
* LocalStore - parquet files with the same interface (offline dev, tests, CI).

All features, raw observations, forecasts and logs go through this module, so
"store all logs in the Feature Store" holds for every component.

Writes are buffered per feature group and flushed once per pipeline step (one
commit / materialisation per step instead of one per row). Reads merge the rows
written by the current process, so an agent sees data an earlier step of the
same run inserted even before it is flushed.
"""
from __future__ import annotations

import atexit
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .utils import log

_STORE = None
_LOCK = threading.Lock()


def _naive(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Make frames written/read through any backend look the same."""
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            s = pd.to_datetime(out[col], utc=True)
            out[col] = s.dt.tz_localize(None)
        elif out[col].dtype == object:
            # keep strings as strings, never mixed types
            out[col] = out[col].where(out[col].isna(), out[col].astype(str))
    return out


class BaseStore:
    backend = "base"

    def __init__(self):
        self._pending: dict[str, list[pd.DataFrame]] = {}
        self._written: dict[str, pd.DataFrame] = {}

    # -- public API ---------------------------------------------------------
    def insert(self, name: str, df: pd.DataFrame, flush: bool = False) -> None:
        if df is None or len(df) == 0:
            return
        if name not in config.FEATURE_GROUPS:
            raise KeyError(f"Unknown feature group '{name}'")
        df = _normalise(df)
        with _LOCK:
            self._pending.setdefault(name, []).append(df)
            prev = self._written.get(name)
            merged = df if prev is None else pd.concat([prev, df], ignore_index=True)
            self._written[name] = merged.drop_duplicates(config.FEATURE_GROUPS[name]["pk"], keep="last")
        if flush:
            self.flush(name)

    def read(self, name: str, since=None, time_col: str | None = None) -> pd.DataFrame:
        """Read a feature group (optionally only rows with time_col >= since)."""
        spec = config.FEATURE_GROUPS[name]
        time_col = time_col or spec["event_time"]
        try:
            df = self._read(name, since, time_col)
        except Exception as exc:  # missing or not yet materialised group
            log.warning("read(%s) failed: %s", name, exc)
            df = pd.DataFrame()
        df = _normalise(df) if not df.empty else df
        extra = self._written.get(name)
        if extra is not None and not extra.empty:
            df = pd.concat([df, extra], ignore_index=True) if not df.empty else extra.copy()
            df = df.drop_duplicates(spec["pk"], keep="last")
        if not df.empty and since is not None and time_col in df:
            col = df[time_col]
            if pd.api.types.is_datetime64_any_dtype(col):
                df = df[col >= _naive(since)]
            else:
                df = df[col >= since]
        return df.reset_index(drop=True)

    def flush(self, name: str | None = None, wait: bool = False) -> None:
        names = [name] if name else list(self._pending)
        for n in names:
            frames = self._pending.pop(n, [])
            if not frames:
                continue
            df = pd.concat(frames, ignore_index=True).drop_duplicates(config.FEATURE_GROUPS[n]["pk"], keep="last")
            try:
                self._write(n, df, wait)
                log.info("Wrote %d rows to feature group '%s' (%s)", len(df), n, self.backend)
            except Exception as exc:
                log.error("Writing %d rows to '%s' failed: %s", len(df), n, exc)
                raise

    # -- backend hooks --------------------------------------------------------
    def _read(self, name, since, time_col) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def _write(self, name, df, wait=False) -> None:  # pragma: no cover
        raise NotImplementedError


class LocalStore(BaseStore):
    """Parquet files under data/store/ with upsert-by-primary-key semantics."""

    backend = "local"

    def __init__(self, root: Path = config.LOCAL_STORE_DIR):
        super().__init__()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.root / f"{name}_v{config.FEATURE_GROUPS[name]['version']}.parquet"

    def _read(self, name, since, time_col):
        p = self._path(name)
        if not p.exists():
            return pd.DataFrame()
        return pd.read_parquet(p)

    def _write(self, name, df, wait=False):
        p = self._path(name)
        if p.exists():
            old = pd.read_parquet(p)
            df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(config.FEATURE_GROUPS[name]["pk"], keep="last")
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)


class HuggingFaceStore(BaseStore):
    """Feature store on a Hugging Face Hub dataset repo.

    Layout: ``feature_store/<group>_v<version>/<YYYY-MM>.parquet``, partitioned
    by the month of the group's event time, so an hourly run rewrites only the
    current month's file. A flush is one commit: for every touched partition the
    latest file is downloaded, merged with the new rows (upsert by primary key)
    and uploaded. The commit is based on the head it read; if another job
    committed in between, the merge is redone on the new head.
    """

    backend = "huggingface"
    PREFIX = "feature_store"
    MAX_COMMIT_ATTEMPTS = 5

    def __init__(self, repo=None):
        super().__init__()
        if repo is None:
            from .hub import HubRepo, resolve_repo_id

            repo_id = resolve_repo_id(config.HF_DATASET_REPO, "agentweather-feature-store", config.HF_TOKEN)
            repo = HubRepo(repo_id, "dataset", token=config.HF_TOKEN, private=config.HF_PRIVATE)
        self.repo = repo
        log.info("Using Hugging Face feature store %s", self.repo.repo_id)

    # -- layout -------------------------------------------------------------------
    def _dir(self, name: str) -> str:
        return f"{self.PREFIX}/{name}_v{config.FEATURE_GROUPS[name]['version']}"

    @staticmethod
    def _partition_keys(df: pd.DataFrame, time_col: str) -> pd.Series:
        if time_col in df and pd.api.types.is_datetime64_any_dtype(df[time_col]):
            keys = df[time_col].dt.strftime("%Y-%m")
            return keys.fillna("unknown")
        return pd.Series("unknown", index=df.index)

    def _files(self, name: str, sha_files=None) -> tuple[str | None, list[str]]:
        sha, files = sha_files or self.repo.snapshot()
        prefix = self._dir(name) + "/"
        return sha, sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))

    # -- read ---------------------------------------------------------------------
    def _read(self, name, since, time_col):
        sha, files = self._files(name)
        if not files:
            return pd.DataFrame()
        if since is not None and time_col == config.FEATURE_GROUPS[name]["event_time"]:
            month = _naive(since).strftime("%Y-%m")
            files = [f for f in files if f.rsplit("/", 1)[-1][:-8] >= month or f.endswith("unknown.parquet")]
        frames = [pd.read_parquet(self.repo.download(f, sha)) for f in files]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # -- write --------------------------------------------------------------------
    def flush(self, name: str | None = None, wait: bool = False) -> None:
        import tempfile

        from .hub import CommitConflict

        names = [name] if name else list(self._pending)
        batch = {}
        for n in names:
            frames = self._pending.pop(n, [])
            if frames:
                pk = config.FEATURE_GROUPS[n]["pk"]
                batch[n] = pd.concat(frames, ignore_index=True).drop_duplicates(pk, keep="last")
        if not batch:
            return
        summary = ", ".join(f"{n} (+{len(df)})" for n, df in batch.items())
        for attempt in range(1, self.MAX_COMMIT_ATTEMPTS + 1):
            with tempfile.TemporaryDirectory() as tmp:
                sha, all_files = self.repo.snapshot(max_age_s=0)
                files = self._build_partitions(batch, sha, set(all_files), Path(tmp))
                try:
                    self.repo.commit(files, f"Ingest: {summary}", parent=sha)
                except CommitConflict:
                    log.warning("Feature store moved on during flush (attempt %d); merging again", attempt)
                    continue
                except Exception as exc:
                    log.error("Writing to the Hugging Face feature store failed: %s", exc)
                    raise
            for n, df in batch.items():
                log.info("Wrote %d rows to feature group '%s' (%s)", len(df), n, self.backend)
            return
        raise RuntimeError(f"Could not commit to {self.repo.repo_id} after {self.MAX_COMMIT_ATTEMPTS} attempts")

    def _build_partitions(self, batch, sha, existing: set, tmp: Path) -> dict:
        files = {}
        for n, df in batch.items():
            spec = config.FEATURE_GROUPS[n]
            keys = self._partition_keys(df, spec["event_time"])
            for key, part in df.groupby(keys, sort=True):
                path = f"{self._dir(n)}/{key}.parquet"
                if path in existing:
                    old = _normalise(pd.read_parquet(self.repo.download(path, sha)))
                    part = pd.concat([old, part], ignore_index=True)
                part = part.drop_duplicates(spec["pk"], keep="last").reset_index(drop=True)
                local = tmp / path.replace("/", "__")
                part.to_parquet(local, index=False)
                files[path] = local
        return files

    def _write(self, name, df, wait=False):  # pragma: no cover - flush() is overridden
        self._pending.setdefault(name, []).append(df)
        self.flush(name)

    def squash_history(self) -> None:
        self.repo.squash_history("Squash feature store history")


class HopsworksStore(BaseStore):
    """Hopsworks Feature Store (offline feature groups)."""

    backend = "hopsworks"

    def __init__(self):
        super().__init__()
        import hopsworks  # heavy import, only when needed

        self.project = hopsworks.login(**config.hopsworks_login_kwargs())
        self.fs = self._open_feature_store()
        self._fgs: dict[str, object] = {}
        log.info("Connected to Hopsworks project '%s'", self.project.name)

    def _open_feature_store(self):
        """Open the project's feature store.

        The default lookup assumes the store is named
        "<project name>_featurestore". Some Hopsworks deployments (for
        example Hopsable) name it differently, so when that lookup fails the
        stores visible to the project are listed and the project's own one
        is used. HOPSWORKS_FEATURE_STORE overrides the choice.
        """
        if config.HOPSWORKS_FEATURE_STORE:
            return self.project.get_feature_store(config.HOPSWORKS_FEATURE_STORE)
        try:
            return self.project.get_feature_store()
        except Exception as exc:  # noqa: BLE001 - fall back to listing the stores
            log.warning("Default feature store lookup failed (%s); listing stores", exc)
        from hopsworks_common import client

        stores = client._get_connection()._feature_store_api._get_all()
        log.info("Feature stores visible to project '%s': %s", self.project.name,
                 [(s.name, s.project_name, s.project_id) for s in stores])
        own = [s for s in stores if s.project_id == self.project.id]
        chosen = (own or stores or [None])[0]
        if chosen is None:
            raise RuntimeError(
                f"Project '{self.project.name}' has no feature store. Open the project in "
                "Hopsworks and enable the Feature Store, or set HOPSWORKS_FEATURE_STORE.")
        log.info("Using feature store '%s'", chosen.name)
        return chosen

    def _get_fg(self, name: str, create: bool = False, sample: pd.DataFrame | None = None):
        if name in self._fgs:
            return self._fgs[name]
        spec = config.FEATURE_GROUPS[name]
        fg = None
        try:
            fg = self.fs.get_feature_group(name, version=spec["version"])
        except Exception:
            fg = None
        if fg is None and create:
            fg = self.fs.get_or_create_feature_group(
                name=name,
                version=spec["version"],
                description=spec["description"],
                primary_key=spec["pk"],
                event_time=spec["event_time"],
                online_enabled=False,
                statistics_config={"enabled": bool(spec.get("stats", False))},
            )
        if fg is not None:
            self._fgs[name] = fg
        return fg

    def _read(self, name, since, time_col):
        fg = self._get_fg(name)
        if fg is None:
            return pd.DataFrame()
        if since is not None:
            value = since
            if isinstance(since, (pd.Timestamp, str)) or hasattr(since, "isoformat"):
                value = _naive(since).to_pydatetime()
            try:
                if time_col == config.FEATURE_GROUPS[name]["event_time"]:
                    return fg.read(dataframe_type="pandas", start_time=value)
                return fg.filter(fg.get_feature(time_col) >= value).read(dataframe_type="pandas")
            except Exception as exc:
                log.warning("Filtered read of %s failed (%s); reading full group", name, exc)
        return fg.read(dataframe_type="pandas")

    def _write(self, name, df, wait=False):
        fg = self._get_fg(name, create=True, sample=df)
        fg.insert(df, write_options={"wait_for_job": bool(wait)})


def get_store() -> BaseStore:
    global _STORE
    if _STORE is None:
        if config.STORE_BACKEND == "huggingface":
            _STORE = HuggingFaceStore()
        elif config.STORE_BACKEND == "hopsworks":
            _STORE = HopsworksStore()
        else:
            _STORE = LocalStore()
            log.info("Using local feature store at %s", config.LOCAL_STORE_DIR)
        atexit.register(_flush_at_exit)
    return _STORE


def _flush_at_exit():
    import logging

    logging.raiseExceptions = False  # stdout may already be closed at interpreter exit
    if _STORE is not None and _STORE._pending:
        try:
            _STORE.flush()
        except Exception as exc:  # pragma: no cover
            log.error("Final flush failed: %s", exc)


def reset_store() -> None:
    """Testing helper."""
    global _STORE
    _STORE = None


def latest_run(df: pd.DataFrame, run_col: str = "run_id", time_col: str = "run_time") -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    last = df.sort_values(time_col)[run_col].iloc[-1]
    return df[df[run_col] == last]


def empty_like(columns) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float) for c in columns})


__all__ = ["get_store", "LocalStore", "HopsworksStore", "latest_run", "reset_store", "np"]
