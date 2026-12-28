"""Thin adapter over the Hugging Face Hub API.

The feature store (a dataset repo) and the model registry (a model repo) only
need five operations: read the head commit, list files, download a file,
download a folder and commit a set of files. Keeping them behind this class
lets the tests swap in a local fake hub (tests/fake_hub.py) and keeps every
huggingface_hub call in one place.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

# Quiet, CI-friendly logs: no upload/download progress bars, no Windows symlink warning.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from . import config
from .utils import log


class CommitConflict(RuntimeError):
    """The repo moved on since the commit we based our changes on."""


def namespace(token: str | None) -> str:
    """HF user or organisation that owns the repos."""
    if config.HF_NAMESPACE:
        return config.HF_NAMESPACE
    if not token:
        raise RuntimeError("Set HF_TOKEN (or HF_NAMESPACE plus explicit repo ids) to use the Hugging Face backend")
    from huggingface_hub import HfApi

    return HfApi(token=token).whoami()["name"]


def resolve_repo_id(explicit: str | None, suffix: str, token: str | None) -> str:
    if explicit:
        return explicit
    return f"{namespace(token)}/{suffix}"


class HubRepo:
    """One Hugging Face repo (dataset or model)."""

    def __init__(self, repo_id: str, repo_type: str, token: str | None = None,
                 private: bool = False, cache_dir: Path | None = None):
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.repo_type = repo_type
        self.token = token
        self.private = private
        self.cache_dir = Path(cache_dir or config.HF_CACHE_DIR)
        self.api = HfApi(token=token)
        self._ensured = False
        self._listing: tuple[float, str | None, list[str]] | None = None

    # -- repo -------------------------------------------------------------------
    def ensure(self) -> None:
        """Create the repo on first write (no-op when it already exists)."""
        if self._ensured:
            return
        self.api.create_repo(self.repo_id, repo_type=self.repo_type, private=self.private, exist_ok=True)
        self._ensured = True

    def head(self) -> str | None:
        """Sha of the latest commit, or None when the repo does not exist yet."""
        from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError

        try:
            info = self.api.repo_info(self.repo_id, repo_type=self.repo_type)
        except (RepositoryNotFoundError, RevisionNotFoundError):
            return None
        return info.sha

    def snapshot(self, max_age_s: float | None = None) -> tuple[str | None, list[str]]:
        """(head sha, files at head), cached for max_age_s seconds."""
        max_age_s = config.HF_LIST_TTL_S if max_age_s is None else max_age_s
        now = time.monotonic()
        if self._listing and now - self._listing[0] < max_age_s:
            return self._listing[1], self._listing[2]
        sha = self.head()
        files = [] if sha is None else self.api.list_repo_files(self.repo_id, repo_type=self.repo_type, revision=sha)
        self._listing = (now, sha, list(files))
        return sha, list(files)

    def invalidate(self) -> None:
        self._listing = None

    # -- read -------------------------------------------------------------------
    def download(self, path: str, revision: str | None) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo_id, path, repo_type=self.repo_type, revision=revision,
                                    token=self.token, cache_dir=self.cache_dir))

    def download_folder(self, prefix: str, local_dir: Path, revision: str | None) -> Path:
        from huggingface_hub import snapshot_download

        snapshot_download(self.repo_id, repo_type=self.repo_type, revision=revision, token=self.token,
                          allow_patterns=[f"{prefix}/*"], local_dir=str(local_dir), cache_dir=self.cache_dir)
        return Path(local_dir) / prefix

    # -- write ------------------------------------------------------------------
    def commit(self, files: dict[str, Path | bytes], message: str, parent: str | None) -> str:
        """Add/replace files in one commit based on `parent` (CommitConflict if stale)."""
        from huggingface_hub import CommitOperationAdd
        from huggingface_hub.utils import HfHubHTTPError

        self.ensure()
        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(src) if isinstance(src, Path) else src)
               for p, src in files.items()]
        try:
            info = self.api.create_commit(self.repo_id, operations=ops, commit_message=message,
                                          repo_type=self.repo_type, parent_commit=parent)
        except HfHubHTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (409, 412):
                raise CommitConflict(str(exc)) from exc
            raise
        self.invalidate()
        return info.oid

    def squash_history(self, message: str) -> None:
        """Drop old commits so hourly rewrites do not pile up storage."""
        self.api.super_squash_history(self.repo_id, repo_type=self.repo_type, commit_message=message)
        self.invalidate()
        log.info("Squashed history of %s", self.repo_id)
