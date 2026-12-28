"""Shared, per-library voice upload admission for workers on the same filesystem."""

import os
import shutil
import stat
import time
from collections.abc import Mapping, Set
from pathlib import Path

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock


class UploadRejected(Exception):
    """A local voice library limit would be exceeded."""


class VoiceUploadAdmission:
    """Serialize only capacity decisions. Each live conversion keeps its own native lock."""

    def __init__(self, root: Path, limits: Mapping[str, int], extensions: Set[str]) -> None:
        self.root = root
        self.limits = limits
        self.extensions = extensions
        self.state = root / ".admission"
        self.guard = FileLock(self.state / "library.lock", timeout=5)
        self.lease: FileLock | None = None
        self.original: Path | None = None
        self.output: Path | None = None

    def _pending(self) -> dict[str, int]:
        """Reclaim dead workers using OS lock ownership, never the age of a slow job."""
        pending = {}
        for directory in self.state.glob("*.pending"):
            voice_id, size, _ = directory.name.rsplit(".", 2)
            probe = FileLock(directory / "lease", timeout=0)
            if probe.acquire():
                probe.release()
                shutil.rmtree(directory)
            else:
                pending[voice_id] = int(size)
        return pending

    @staticmethod
    def _safe_stat(path: Path) -> os.stat_result | None:
        try:
            return path.lstat()
        except OSError:
            return None

    def _recent(self) -> int:
        """Retain hourly charges across deletes and also count untracked filesystem imports."""
        cutoff = time.time() - 3600
        recent = set()
        for marker in self.state.glob("*.done"):
            st = self._safe_stat(marker)
            if st is None:
                continue
            if st.st_mtime > cutoff:
                recent.add(marker.stem)
            else:
                marker.unlink(missing_ok=True)
        count = len(recent)
        for original in (self.root / "uploads").glob("*"):
            st = self._safe_stat(original)
            if st is None or not stat.S_ISREG(st.st_mode) or st.st_mtime <= cutoff:
                continue
            # Match at most one on-disk original to a completion marker. An
            # additional import with the same ID prefix is a separate upload.
            voice_id = original.name.partition("_")[0]
            if voice_id in recent:
                recent.remove(voice_id)
            else:
                count += 1
        return count

    def _library_bytes(self) -> int:
        """Count user files including imports, excluding cache and internal bookkeeping."""
        total = 0
        registry = DatabasePaths.VOICE_REGISTRY_DB_NAME
        for path in self.root.iterdir():
            if path in (self.state, self.root / "providers"):
                continue
            if path.name in (registry, registry + "-wal", registry + "-shm", registry + "-journal"):
                continue
            st = self._safe_stat(path)
            if st is None:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
            elif stat.S_ISDIR(st.st_mode) and not path.is_symlink():
                for file in path.rglob("*"):
                    fst = self._safe_stat(file)
                    if fst is not None and stat.S_ISREG(fst.st_mode):
                        total += fst.st_size
        return total

    def _check(self, required: int, replacing: str | None = None) -> None:
        pending = self._pending()
        if replacing is None and len(pending) >= self.limits["concurrent_processing"]:
            raise UploadRejected("Maximum concurrent voice processing limit reached")
        # Published pairs are already included in all three filesystem totals.
        processed = []
        for path in (self.root / "processed").glob("*"):
            if path.suffix.lower() not in self.extensions:
                continue
            st = self._safe_stat(path)
            if st is not None and stat.S_ISREG(st.st_mode):
                processed.append(path.stem)
        for voice_id in processed:
            pending.pop(voice_id, None)
        if replacing is not None:
            pending.pop(replacing)
        hourly = self.limits["upload_per_hour"]
        if self._recent() + len(pending) >= hourly:
            raise UploadRejected(f"Rate limit exceeded: {hourly} uploads per hour")
        maximum = self.limits["max_voices_per_user"]
        if len(processed) + len(pending) >= maximum:
            raise UploadRejected(f"Maximum voice limit reached: {maximum} voices")
        self._check_storage(required + sum(pending.values()))

    def _check_storage(self, required: int) -> None:
        limit = self.limits["total_storage_mb"]
        if self._library_bytes() + required > limit * 1024 * 1024:
            raise UploadRejected(f"Storage quota exceeded: {limit}MB")

    def check(self) -> None:
        """Inspect available capacity without acquiring a processing slot."""
        with self.guard:
            self._check(0)

    def reserve(self, voice_id: str, original_bytes: int) -> Path:
        """Estimate one copy for the conversion. Stage both files outside discovery."""
        estimate = 2 * original_bytes
        with self.guard:
            self._check(estimate)
            directory = self.state / f"{voice_id}.{estimate}.pending"
            directory.mkdir()
            lease = FileLock(directory / "lease", timeout=0)
            if not lease.acquire():
                raise OSError("Could not reserve voice upload")
            self.lease = lease
            return directory

    def publish(self, original: Path, output: Path) -> Path:
        """Replace this estimate with measured sizes before exposing either file."""
        with self.guard:
            self._check(original.stat().st_size + output.stat().st_size, replacing=output.stem)
            uploads_dir = self.root / "uploads"
            processed_dir = self.root / "processed"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            processed_dir.mkdir(parents=True, exist_ok=True)
            self.original = original.replace(uploads_dir / original.name)
            self.output = output.replace(processed_dir / output.name)
            return self.output

    def complete(self) -> None:
        """Include any new reference metadata and record the rolling hourly charge."""
        if self.output is None:
            raise RuntimeError("Voice upload has not been published")
        with self.guard:
            self._check_storage(0)
            (self.state / f"{self.output.stem}.done").touch()

    def _rollback_published(self) -> None:
        """Remove published files and any completion marker for an uncommitted upload."""
        if self.output is not None:
            self.output.unlink(missing_ok=True)
            (self.state / f"{self.output.stem}.done").unlink(missing_ok=True)
        if self.original is not None:
            self.original.unlink(missing_ok=True)

    def release(self, success: bool) -> None:
        """Roll back failed publications before returning the slot to other workers."""
        if self.lease is None:
            return
        try:
            with self.guard:
                if not success:
                    self._rollback_published()
                self.lease.release()
                shutil.rmtree(self.lease.path.parent)
        except (OSError, RuntimeError):
            # Even a guard timeout or rollback error must not leave published
            # unbilled files exposed or leak a live descriptor. The next scan
            # can reclaim the abandoned directory.
            try:
                if not success:
                    self._rollback_published()
            finally:
                self.lease.release()
            raise
