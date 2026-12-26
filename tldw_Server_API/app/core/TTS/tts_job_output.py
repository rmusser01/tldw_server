"""Private spooling and replayable publication of a single long-form speech output."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, BinaryIO

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker


class SpeechLeaseLost(Exception):
    """Another worker owns this attempt or the job was cancelled."""


class SpeechWriteError(Exception):
    """An audio chunk could not be persisted."""


_ROUTE_FIELDS = (
    "requested_backend",
    "requested_model",
    "actual_backend",
    "actual_model",
    "fallback_used",
    "conversion_used",
)


class AudioSpool:
    """One private, unbuffered file shared by speech and audiobook streaming paths."""

    def __init__(self, root: Path | Callable[[], Path]) -> None:
        self.root = root
        self.stage: Path | None = None
        self.stream: BinaryIO | None = None
        self.size = 0

    def append(self, data: bytes) -> None:
        """Persist each provider chunk before advancing the async iterator."""
        try:
            if self.stream is None:
                root = self.root() if callable(self.root) else self.root
                self.stage = Path(tempfile.mkdtemp(dir=root, prefix=".tts-"))
                self.stream = (self.stage / "audio").open("xb", buffering=0)
            view = memoryview(data)
            written = 0
            while written < len(view):
                chunk_written = self.stream.write(view[written:])
                if not chunk_written:
                    raise OSError("Incomplete speech write")
                written += chunk_written
            self.size += written
        except OSError as exc:
            raise SpeechWriteError from exc

    @staticmethod
    def _remove_stage(stage: Path) -> None:
        """Delete only this worker's known files, never follow arbitrary directory trees."""
        try:
            if stage.is_symlink():
                return
            (stage / "metadata.json").unlink(missing_ok=True)
            (stage / "audio").unlink(missing_ok=True)
            stage.rmdir()
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.bind(error_type=type(exc).__name__).warning("Could not remove TTS spool")

    def close(self) -> None:
        """Discard unpublished, incomplete audio on any exit."""
        try:
            if self.stream is not None:
                self.stream.close()
        finally:
            if self.stage is not None:
                self._remove_stage(self.stage)

    async def __aenter__(self) -> AudioSpool:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self.stream is not None or self.stage is not None:
            await await_owned_worker(asyncio.to_thread(self.close))

    async def write(self, data: bytes) -> None:
        """Keep at most one write in flight, including during cancellation."""
        if data:
            await await_owned_worker(asyncio.to_thread(self.append, data))

    def _finish(self) -> Path:
        if self.stream is None or self.stage is None or not self.size:
            raise ValueError("Missing speech spool")
        os.fsync(self.stream.fileno())
        self.stream.close()
        return self.stage

    def _publish_segment(self, path: Path) -> None:
        stage = self._finish()
        os.replace(stage / "audio", path)

    async def publish_segment(self, path: Path) -> None:
        """Replace only a job-owned temporary audiobook segment, never a catalogued output."""
        await await_owned_worker(asyncio.to_thread(self._publish_segment, path))


class SpeechOutput(AudioSpool):
    """Own a private spool until a complete recording can be committed or recovered."""

    def __init__(self, job: dict[str, Any], owner: str, fmt: str) -> None:
        self.owner = owner
        self.job_id = int(job["id"])
        self.lease = job.get("lease_id")
        identity = f"{owner}:{self.job_id}:{job.get('uuid') or ''}"
        self.token = hashlib.sha256(identity.encode()).hexdigest()
        self.key = f"tts_audio:{self.token}"
        self.fmt = fmt
        self.filename = f"tts_job_{self.job_id}.{fmt}"
        super().__init__(lambda: DatabasePaths.get_user_outputs_dir(owner))
        self.durable_job = bool(job.get("uuid"))

    def _receipt(self, db: CollectionsDatabase, root: Path) -> dict[str, Any] | None:
        try:
            row = db.get_output_artifact_by_idempotency_key(self.key)
        except KeyError:
            return None
        if row.job_id != self.job_id or row.type != "tts_audio" or row.format != self.fmt:
            raise ValueError("Speech receipt mismatch")
        path = root / db.resolve_output_storage_path(row.storage_path)
        if row.metadata_json is None:
            raise ValueError("Missing speech receipt metadata")
        metadata = json.loads(row.metadata_json)
        self._validate_recording(path, metadata)
        return self._result(row, metadata)

    @staticmethod
    def _validate_recording(path: Path, metadata: dict[str, Any]) -> None:
        """Require the nonempty file and integer size written by the spool."""
        if not isinstance(metadata, dict) or type(metadata.get("bytes")) is not int or metadata["bytes"] <= 0:
            raise ValueError("Invalid speech output size")
        if path.is_symlink() or not path.is_file() or path.stat().st_size != metadata["bytes"]:
            raise ValueError("Speech output missing or incomplete")

    @staticmethod
    def _result(row: Any, metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            "output_id": row.id,
            "storage_path": row.storage_path,
            "format": row.format,
            "bytes": metadata["bytes"],
            **{name: metadata[name] for name in _ROUTE_FIELDS if name in metadata},
        }

    def _register(self, db: CollectionsDatabase, ready: Path, metadata: dict[str, Any]) -> dict[str, Any]:
        source = ready / "audio"
        target = ready.parent / db.resolve_output_storage_path(self.filename)
        self._validate_recording(source, metadata)
        try:
            os.link(source, target)
        except FileExistsError:
            # A process can die between linking the complete file and inserting the row.
            if target.is_symlink() or not target.samefile(source):
                self._remove_stage(ready)
                raise
        except OSError:
            # Keep the sealed .ready stage intact so transient filesystem errors remain recoverable on retry.
            raise

        try:
            row = db.create_output_artifact(
                type_="tts_audio",
                title=f"TTS Job {self.job_id}",
                format_=self.fmt,
                storage_path=self.filename,
                metadata_json=json.dumps(metadata),
                job_id=self.job_id,
                idempotency_key=self.key,
            )
        except Exception:
            # A driver can raise after committing. Never remove an acknowledged output.
            result = self._receipt(db, ready.parent)
            if result is None:
                if not target.is_symlink() and target.samefile(source):
                    target.unlink()
                raise
        else:
            result = self._result(row, metadata)
        self._remove_stage(ready)
        return result

    def publish(
        self, jm: JobManager, open_catalog: Callable[..., CollectionsDatabase], metadata: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any] | None, bool]:
        """Publish once, or recover a sealed recording without repeating synthesis.

        The Jobs lock orders only the short publication step against lease handoff.
        A directory rename seals metadata and audio together on the output filesystem.
        A hard link exposes the complete audio without ever replacing another output.
        """
        root = DatabasePaths.get_user_outputs_dir(self.owner)
        ready = root / f".tts-{self.token}.ready"
        if metadata is not None:
            stage = self._finish()
            metadata = {**metadata, "bytes": self.size}
            with (stage / "metadata.json").open("x", encoding="utf-8") as out:
                json.dump(metadata, out)
                out.flush()
                os.fsync(out.fileno())

        with open_catalog(user_id=self.owner) as db:
            if metadata is None:
                existing = self._receipt(db, root)
                if existing is not None:
                    self._remove_stage(ready)
                    return existing, False
                if not ready.is_dir() or ready.is_symlink():
                    return None, False

            if self.durable_job and not self.lease:
                raise SpeechLeaseLost
            guard = jm.lock_live_lease(self.job_id, self.lease) if self.lease else nullcontext(True)
            with guard as live:
                if not live:
                    raise SpeechLeaseLost
                if metadata is None:
                    with (ready / "metadata.json").open(encoding="utf-8") as src:
                        metadata = json.load(src)
                else:
                    stage.rename(ready)
                    self.stage = None
                return self._register(db, ready, metadata), True
