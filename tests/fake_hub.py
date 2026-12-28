"""In-memory stand-in for agentweather.hub.HubRepo (no network)."""
from __future__ import annotations

from pathlib import Path

from agentweather.hub import CommitConflict


class FakeHubRepo:
    def __init__(self, root: Path, repo_id: str = "tester/agentweather-test"):
        self.repo_id = repo_id
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.commits: list[tuple[str, dict[str, bytes], str]] = []  # (sha, files, message)
        self.conflicts_to_raise = 0

    # state at head
    def _head_files(self) -> dict[str, bytes]:
        return dict(self.commits[-1][1]) if self.commits else {}

    def head(self):
        return self.commits[-1][0] if self.commits else None

    def snapshot(self, max_age_s=None):
        return self.head(), sorted(self._head_files())

    def invalidate(self):
        pass

    def _files_at(self, revision):
        for sha, files, _ in self.commits:
            if sha == revision:
                return files
        if revision is None:
            return self._head_files()
        raise FileNotFoundError(f"unknown revision {revision}")

    def download(self, path, revision):
        data = self._files_at(revision)[path]
        out = self.root / "dl" / str(revision) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return out

    def download_folder(self, prefix, local_dir, revision):
        files = self._files_at(revision)
        for path, data in files.items():
            if path.startswith(prefix + "/"):
                out = Path(local_dir) / path
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
        return Path(local_dir) / prefix

    def commit(self, files, message, parent):
        if self.conflicts_to_raise > 0:
            self.conflicts_to_raise -= 1
            # simulate another writer committing first
            other = self._head_files()
            other["other_writer.txt"] = b"x"
            self.commits.append((f"sha{len(self.commits) + 1}", other, "other writer"))
            raise CommitConflict("stale parent")
        if parent != self.head():
            raise CommitConflict("stale parent")
        new = self._head_files()
        for path, src in files.items():
            new[path] = Path(src).read_bytes() if isinstance(src, Path) else bytes(src)
        sha = f"sha{len(self.commits) + 1}"
        self.commits.append((sha, new, message))
        return sha

    def squash_history(self, message):
        files = self._head_files()
        self.commits = [(f"sha{len(self.commits) + 1}", files, message)]
