"""Helpers for writing internal deep research artifacts."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import sqlite3
import uuid
from collections.abc import Sequence
from itertools import batched
from pathlib import Path
from typing import Any, Callable

from tldw_Server_API.app.core.DB_Management.db_path_utils import normalize_output_storage_filename
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import (
    ResearchArtifactRow,
    ResearchSessionsDB,
)
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
from tldw_Server_API.app.core.Utils.path_utils import safe_join


class ResearchCleanupPending(RuntimeError):
    """The logical deletion committed and its physical cleanup can be retried."""


# The current writer owns this namespace inside its private, hashed session directory.
_GENERATED_LEAF = re.compile(r"artifact_[a-f0-9]{64}\.v[0-9]+\.[a-f0-9]{32}(?:\..+)?")
_LEGACY_SESSION_ID = re.compile(r"rs_[0-9a-f]{12}")
_STAGING_LEAF = re.compile(r"\.(.+)\.[a-f0-9]{32}\.tmp")
_CLEANUP_PAGE = 128


class ResearchArtifactStore:
    """Write internal artifacts to disk and register them in the research manifest."""

    def __init__(self, *, base_dir: str | Path, db: ResearchSessionsDB):
        self.base_dir = Path(base_dir).resolve(strict=False)
        self.db = db

    def _publication_lock(self, session_id: str) -> FileLock:
        # A fixed number of persistent lock anchors avoids unlinking a live inode.
        shard = hashlib.sha256(session_id.encode()).hexdigest()[:2]
        database = self.db.db_path.resolve()
        return FileLock(database.with_name(f".{database.name}.artifacts-{shard}.lock"))

    def delete_outputs(self, owner: str, session_id: str) -> None:
        """Fence writers and retain the cleanup receipt until every owned unlink succeeds."""
        with self._publication_lock(session_id):
            root = self.db.begin_output_cleanup(session_id, owner, self.base_dir)
            try:
                self._remove_output_files(root, session_id)
                self.db.finish_output_cleanup(session_id, owner)
            except (OSError, sqlite3.Error) as exc:
                raise ResearchCleanupPending("research_output_cleanup_pending") from exc

    def _output_directories(self, root: Path, session_id: str) -> set[Path]:
        if root.resolve(strict=False) != root:
            raise OSError("Research output root changed since the deletion was recorded")
        current = self._safe_session_component(session_id)
        components = [current]
        # Older ResearchSessionsDB releases assigned rs_<12 hex> and used that ID verbatim.
        if _LEGACY_SESSION_ID.fullmatch(session_id):
            components.append(session_id)
        parents = set()
        for component in components:
            directory = safe_join(str(root), f"research/{component}")
            if directory is None:
                raise OSError("Research output directory is no longer available at its owned path")
            parents.add(Path(directory))
        return parents

    def _remove_output_files(self, root: Path, session_id: str) -> None:
        parents = self._output_directories(root, session_id)
        origin = (str(root), session_id)

        after = 0
        while rows := self.db.cleanup_manifest_page(session_id, after, _CLEANUP_PAGE):
            paths = []
            owned = {}
            for row in rows:
                path = Path(os.path.abspath(row["storage_path"]))
                paths.append(path)
                if path.parent in parents and self._matches_recorded_leaf(path.name, row["artifact_name"]):
                    owned[str(path)] = origin
            self._unlink_unreferenced(paths, owned, parents)
            after = rows[-1]["id"]

        # A process can stop after installing bytes and before registering their manifest.
        # Only recognize the writer's unique output and staging names in its own directory.
        current_dir = root / "research" / self._safe_session_component(session_id)
        try:
            with os.scandir(current_dir) as entries:
                candidates = (current_dir / e.name for e in entries if self._is_generated_leaf(e.name))
                for batch in batched(candidates, _CLEANUP_PAGE):
                    self._unlink_unreferenced(batch, {str(path): origin for path in batch}, parents)
        except FileNotFoundError:
            pass
        self._remove_empty_directories(parents)

    @staticmethod
    def _remove_empty_directories(parents: set[Path]) -> None:
        for directory in parents:
            try:
                directory.rmdir()
            except FileNotFoundError:
                pass
            except OSError as exc:
                if exc.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
                    raise

    @staticmethod
    def _is_generated_leaf(name: str) -> bool:
        staged = _STAGING_LEAF.fullmatch(name)
        return bool(_GENERATED_LEAF.fullmatch(staged[1] if staged else name))

    @classmethod
    def _matches_recorded_leaf(cls, leaf: str, artifact_name: str) -> bool:
        try:
            name = cls._safe_artifact_name(artifact_name)
        except ValueError:
            return False
        for base in (name, cls._storage_file_name(name)):
            if leaf == base:
                return True
            suffix = "".join(Path(base).suffixes)
            stem = base.removesuffix(suffix) if suffix else base
            if re.fullmatch(re.escape(stem) + r"\.v[0-9]+\.[0-9a-f]{32}" + re.escape(suffix), leaf):
                return True
        return False

    def _unlink_unreferenced(
        self, paths: Sequence[Path], owned: dict[str, tuple[str, str]], parents: set[Path]
    ) -> None:
        aliases = {str(path): str(path) for path in paths}
        for path in paths:
            try:
                # Early artifact stores kept relative output roots as supplied.
                aliases[os.path.relpath(path)] = str(path)
            except ValueError:
                pass  # Windows paths on a different drive have no relative spelling.
        with self.db.retire_output_paths(owned, aliases) as available:
            for raw, (root, session_id) in available.items():
                path = Path(raw)
                if raw not in owned:
                    # Last reader of a previously deleted run's output. Revalidate
                    # the original scope even though this reader has a different root.
                    if path.parent not in self._output_directories(Path(root), session_id):
                        raise OSError("Shared research output no longer belongs to its recorded directory")
                path.unlink(missing_ok=True)
                if path.parent not in parents:
                    self._remove_empty_directories({path.parent})

    @staticmethod
    def _safe_session_component(session_id: str) -> str:
        raw = str(session_id or "").strip()
        if not raw:
            raise ValueError("session_id must contain at least one safe character")
        return f"session_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]}"

    def _resolve_artifact_path(self, session_id: str, safe_name: str) -> Path:
        base = Path(safe_join(
            str(self.base_dir),
            "research",
            error_factory=lambda _exc: ValueError("artifact research path escapes output directory"),
        ))
        session_dir = Path(safe_join(
            str(base),
            self._safe_session_component(session_id),
            error_factory=lambda _exc: ValueError("artifact session path escapes research directory"),
        ))
        session_dir.mkdir(parents=True, exist_ok=True)
        path = (session_dir / safe_name).resolve(strict=False)
        # Windows can distinguish case-only sibling directories; compare the
        # canonical spelling while preserving links within this same session.
        # The root itself is not an artifact: versioning it would name a sibling.
        canonical_path = str(path)
        session_root = str(session_dir)
        if not canonical_path.startswith(os.path.join(session_root, "")):
            raise ValueError("artifact path escapes session directory")
        return path

    @staticmethod
    def _safe_artifact_name(artifact_name: str) -> str:
        return normalize_output_storage_filename(
            artifact_name,
            allow_absolute=False,
            reject_relative_with_separators=True,
            expand_user=False,
        )

    @staticmethod
    def _storage_file_name(safe_name: str) -> str:
        suffix = "".join(Path(safe_name).suffixes)
        digest = hashlib.sha256(safe_name.encode("utf-8")).hexdigest()
        return f"artifact_{digest}{suffix}"

    def _artifact_path(self, session_id: str, artifact_name: str) -> Path:
        safe_name = self._safe_artifact_name(artifact_name)
        storage_name = self._storage_file_name(safe_name)
        return self._resolve_artifact_path(session_id, storage_name)

    def _versioned_artifact_path(self, session_id: str, artifact_name: str, artifact_version: int) -> Path:
        path = self._artifact_path(session_id, artifact_name)
        unique_suffix = uuid.uuid4().hex
        suffix = "".join(path.suffixes)
        if suffix:
            stem = path.name[: -len(suffix)]
            return path.with_name(f"{stem}.v{artifact_version}.{unique_suffix}{suffix}")
        return path.with_name(f"{path.name}.v{artifact_version}.{unique_suffix}")

    @staticmethod
    def _write_bytes_atomically(path: Path, encoded: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_path.write_bytes(encoded)
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def _next_version(self, session_id: str, artifact_name: str) -> int:
        latest = self.db.get_latest_artifact(session_id, artifact_name)
        return latest.artifact_version + 1 if latest else 1

    def _latest_artifact(self, session_id: str, artifact_name: str) -> ResearchArtifactRow | None:
        return self.db.get_latest_artifact(session_id, self._safe_artifact_name(artifact_name))

    @staticmethod
    def _artifact_event_payload(
        *,
        artifact_name: str,
        artifact_version: int,
        content_type: str,
        phase: str,
        job_id: str | None,
    ) -> dict[str, Any]:
        return {
            "artifact_name": artifact_name,
            "artifact_version": artifact_version,
            "content_type": content_type,
            "phase": phase,
            "job_id": job_id,
        }

    def _write_artifact(
        self,
        *,
        owner_user_id: int | str,
        session_id: str,
        artifact_name: str,
        encoded: bytes,
        content_type: str,
        phase: str,
        job_id: str | None,
        register: Callable[..., tuple[ResearchArtifactRow, object]] | None = None,
    ) -> ResearchArtifactRow:
        """Publish one registered immutable version; never overwrite an unregistered alias."""
        with self._publication_lock(session_id):
            self.db.assert_phase_writer()
            owner_user_id = str(owner_user_id)
            session = self.db.get_session(session_id)
            if session is None or session.owner_user_id != owner_user_id:
                raise KeyError(session_id)
            safe_name = self._safe_artifact_name(artifact_name)
            next_version = self._next_version(session_id, safe_name)
            path = self._versioned_artifact_path(session_id, safe_name, next_version)
            try:
                self._write_bytes_atomically(path, encoded)
                artifact, _ = (register or self.db.record_artifact_with_event)(
                    owner_user_id=owner_user_id,
                    session_id=session_id,
                    artifact_name=safe_name,
                    artifact_version=next_version,
                    storage_path=str(path),
                    content_type=content_type,
                    byte_size=len(encoded),
                    checksum=hashlib.sha256(encoded).hexdigest(),
                    phase=phase,
                    job_id=job_id,
                    event_type="artifact",
                    event_payload=self._artifact_event_payload(
                        artifact_name=safe_name,
                        artifact_version=next_version,
                        content_type=content_type,
                        phase=phase,
                        job_id=job_id,
                    ),
                )
                return artifact
            except BaseException as error:
                # A lost acknowledgement may already have committed this exact registered version.
                try:
                    registered = any(row.storage_path == str(path) for row in self.db.list_artifacts(session_id))
                except Exception:  # noqa: BLE001 -- Unknown readback must retain the file and re-raise the original failure.
                    error.add_note("Research artifact retained because manifest acknowledgement is unknown.")
                else:
                    if not registered:
                        path.unlink(missing_ok=True)
                raise

    def write_json(
        self,
        *,
        owner_user_id: int | str,
        session_id: str,
        artifact_name: str,
        payload: dict[str, Any],
        phase: str,
        job_id: str | None,
        register: Callable[..., tuple[ResearchArtifactRow, object]] | None = None,
    ) -> ResearchArtifactRow:
        return self._write_artifact(
            owner_user_id=owner_user_id,
            session_id=session_id,
            artifact_name=artifact_name,
            encoded=json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"),
            content_type="application/json",
            phase=phase,
            job_id=job_id,
            register=register,
        )

    def write_jsonl(
        self,
        *,
        owner_user_id: int | str,
        session_id: str,
        artifact_name: str,
        records: list[dict[str, Any]],
        phase: str,
        job_id: str | None,
    ) -> ResearchArtifactRow:
        return self._write_artifact(
            owner_user_id=owner_user_id,
            session_id=session_id,
            artifact_name=artifact_name,
            encoded="".join(f"{json.dumps(record, sort_keys=True)}\n" for record in records).encode("utf-8"),
            content_type="application/x-ndjson",
            phase=phase,
            job_id=job_id,
        )

    def write_text(
        self,
        *,
        owner_user_id: int | str,
        session_id: str,
        artifact_name: str,
        content: str,
        phase: str,
        job_id: str | None,
        content_type: str = "text/plain",
    ) -> ResearchArtifactRow:
        return self._write_artifact(
            owner_user_id=owner_user_id,
            session_id=session_id,
            artifact_name=artifact_name,
            encoded=content.encode("utf-8"),
            content_type=content_type,
            phase=phase,
            job_id=job_id,
        )

    def _recorded_artifact_path(self, artifact: ResearchArtifactRow) -> Path:
        """Read the registered file within its current or historical session directory."""
        session_id = artifact.session_id
        recorded = Path(artifact.storage_path).absolute()
        component = self._safe_session_component(session_id)
        if (
            _LEGACY_SESSION_ID.fullmatch(session_id)
            and str(recorded.parent) == str(self.base_dir / "research" / session_id)
            and self._matches_recorded_leaf(recorded.name, artifact.artifact_name)
        ):
            component = session_id
        session_dir = Path(safe_join(
            str(self.base_dir),
            f"research/{component}",
            error_factory=lambda _exc: ValueError("Invalid artifact storage path"),
        ))
        try:
            relative_path = recorded.relative_to(session_dir)
        except ValueError as exc:
            raise ValueError("Invalid artifact storage path") from exc
        return Path(safe_join(
            str(session_dir),
            str(relative_path),
            error_factory=lambda _exc: ValueError("Invalid artifact storage path"),
        ))

    def read_json(self, *, session_id: str, artifact_name: str) -> dict[str, Any] | None:
        artifact = self._latest_artifact(session_id, artifact_name)
        if artifact is None:
            return None
        path = self._recorded_artifact_path(artifact)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def read_jsonl(self, *, session_id: str, artifact_name: str) -> list[dict[str, Any]] | None:
        artifact = self._latest_artifact(session_id, artifact_name)
        if artifact is None:
            return None
        path = self._recorded_artifact_path(artifact)
        if not path.exists():
            return None
        records: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                if isinstance(payload, dict):
                    records.append(payload)
                else:
                    return None
        except json.JSONDecodeError:
            return None
        return records

    def read_text(self, *, session_id: str, artifact_name: str) -> str | None:
        artifact = self._latest_artifact(session_id, artifact_name)
        if artifact is None:
            return None
        path = self._recorded_artifact_path(artifact)
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")
