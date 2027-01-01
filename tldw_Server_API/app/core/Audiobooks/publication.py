"""Publish immutable audiobook files and their owner quota and project records together."""
from __future__ import annotations

import errno
import json
import os
import shutil
import stat
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.config import get_config_value
from tldw_Server_API.app.core.config_sections.audio import (
    audiobook_artifact_quota_mb_env,
    audiobook_quota_recompute_env,
)
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.testing import is_truthy

OUTPUT_TYPE_AUDIO = "audiobook_audio"
OUTPUT_TYPE_SUBTITLE = "audiobook_subtitle"
OUTPUT_TYPE_ALIGNMENT = "audiobook_alignment"
OUTPUT_TYPE_PACKAGE = "audiobook_package"

OUTPUT_TO_ARTIFACT_TYPE = {
    OUTPUT_TYPE_AUDIO: "audio",
    OUTPUT_TYPE_SUBTITLE: "subtitle",
    OUTPUT_TYPE_ALIGNMENT: "alignment",
    OUTPUT_TYPE_PACKAGE: "package",
}

class AudiobookJobError(Exception):
    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class AudiobookArtifactQuota:
    limit_bytes: int
    used_bytes: int = 0


def _resolve_audiobook_artifact_quota_bytes() -> int | None:
    env_val = audiobook_artifact_quota_mb_env()
    cfg_val = get_config_value("Audiobooks", "artifact_quota_mb")
    raw = env_val if env_val not in (None, "") else cfg_val
    if raw is None:
        return None
    try:
        mb_val = float(raw)
    except (TypeError, ValueError):
        return None
    if mb_val <= 0:
        return None
    return int(mb_val * 1024 * 1024)


def _should_recompute_audiobook_usage() -> bool:
    env_val = audiobook_quota_recompute_env()
    cfg_val = get_config_value("Audiobooks", "artifact_quota_recompute")
    raw = env_val if env_val not in (None, "") else cfg_val
    if raw is None:
        return False
    return is_truthy(str(raw).strip().lower())


def audiobook_quota(collections_db: CollectionsDatabase) -> AudiobookArtifactQuota | None:
    limit_bytes = _resolve_audiobook_artifact_quota_bytes()
    if limit_bytes is None:
        return None
    if _should_recompute_audiobook_usage():
        collections_db.recompute_audiobook_output_usage()
    return AudiobookArtifactQuota(limit_bytes=limit_bytes)


def _merge_metadata_with_bytes(metadata_json: str | None, size_bytes: int | None) -> str | None:
    if size_bytes is None:
        return metadata_json
    payload: dict[str, Any]
    if metadata_json:
        try:
            raw = json.loads(metadata_json)
        except json.JSONDecodeError:
            raw = None
        payload = raw if isinstance(raw, dict) else {"metadata": raw}
    else:
        payload = {}
    payload["byte_size"] = int(size_bytes)
    return json.dumps(payload)


def _create_named_audiobook_output(
    collections_db: CollectionsDatabase,
    *,
    download_filename: str | None,
    project_db_id: int | None,
    type_: str,
    title: str,
    format_: str,
    storage_path: str,
    metadata_json: str | None,
    job_id: int | None,
    connection: Any,
    retention_until: str | None,
) -> CollectionsDatabase.OutputArtifactRow:
    """Select the existing human-readable title under the owner's publication lock."""
    metadata = json.loads(metadata_json or "{}")
    candidate = title
    if download_filename is not None and project_db_id is not None:
        occurrence = 0
        while True:
            try:
                collections_db.get_output_artifact_by_title(candidate, format_, connection=connection)
            except KeyError:
                break
            occurrence += 1
            label = str(project_db_id) if occurrence == 1 else f"{project_db_id}, {occurrence}"
            candidate = f"{title} (project {label})"
        metadata.update(download_filename=download_filename, original_title=candidate)
    return collections_db.create_output_artifact(
        type_=type_, title=candidate, format_=format_, storage_path=storage_path,
        metadata_json=json.dumps(metadata), job_id=job_id, connection=connection, retention_until=retention_until,
        idempotency_key=f"audiobook:{job_id}:{storage_path}" if job_id is not None else None,
    )


def _link_metadata(metadata_json: str | None, storage_path: str) -> str:
    try:
        metadata = json.loads(metadata_json or "{}")
    except (TypeError, ValueError):
        metadata = metadata_json
    if not isinstance(metadata, dict):
        metadata = {"metadata": metadata}
    return json.dumps({**metadata, "worker_output_path": storage_path})


def publish_audiobook_output(
    collections_db: CollectionsDatabase,
    *,
    download_filename: str | None = None,
    output_type: str,
    title: str,
    format_: str,
    storage_path: str,
    metadata_json: str | None,
    job_id: int | None,
    project_db_id: int | None,
    outputs_dir: Path,
    quota_tracker: AudiobookArtifactQuota | None = None,
    publish_dir: Path | None = None,
    claim: Callable[[], AbstractContextManager] = nullcontext,
    prior_outputs: dict[str, int] | None = None,
    resuming: bool = False,
    retention_until: str | None = None,
) -> CollectionsDatabase.OutputArtifactRow:
    normalized_path = collections_db.resolve_output_storage_path(storage_path)
    file_path = outputs_dir / normalized_path
    try:
        # Open for reading before publishing. A special file must not block this worker.
        descriptor = os.open(file_path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            info = os.fstat(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise AudiobookJobError("audiobook_output_unavailable") from exc
    if not stat.S_ISREG(info.st_mode):
        raise AudiobookJobError("audiobook_output_unavailable")
    size_bytes = info.st_size

    destination = (publish_dir or outputs_dir) / normalized_path
    installed = False
    staged_link = None
    try:
        if destination != file_path:
            # Prepare data before taking either DB lock. Only the rename runs under the fence.
            staged_link = file_path.with_suffix(file_path.suffix + ".publish")
            try:
                os.link(file_path, staged_link)
            except OSError as exc:
                if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP}:
                    raise
                shutil.copyfile(file_path, staged_link)
        with claim():
            with collections_db.transaction() as conn:
                used = collections_db.lock_audiobook_usage(conn)
                if job_id is not None:
                    previous = None
                    if prior_outputs and normalized_path in prior_outputs:
                        try:
                            previous = collections_db.get_output_artifact(prior_outputs[normalized_path], connection=conn)
                        except KeyError as exc:
                            raise AudiobookJobError("audiobook_output_removed", retryable=False) from exc
                    else:
                        try:
                            previous = collections_db.get_output_artifact_by_idempotency_key(
                                f"audiobook:{job_id}:{normalized_path}", connection=conn,
                            )
                        except KeyError:
                            pass
                    if previous is None and resuming and project_db_id is not None:
                        # Older workers committed output, usage and link independently.
                        previous = collections_db.find_audiobook_output(job_id, normalized_path, conn)
                        if previous is not None:
                            if previous.type != output_type or previous.format != format_:
                                raise AudiobookJobError("audiobook_historical_output_conflict", retryable=False)
                            collections_db.lock_audiobook_usage(conn, recompute=True)
                            collections_db.create_audiobook_artifact(
                                project_id=project_db_id, artifact_type=OUTPUT_TO_ARTIFACT_TYPE[output_type],
                                format_=format_, output_id=previous.id,
                                metadata_json=_link_metadata(previous.metadata_json, normalized_path), connection=conn,
                            )
                    if previous is not None:
                        if not ((publish_dir or outputs_dir) / previous.storage_path).is_file():
                            raise AudiobookJobError("audiobook_output_unavailable")
                        return previous
                else:
                    try:
                        return collections_db.get_output_artifact_by_title(title, format_, connection=conn)
                    except KeyError:
                        pass
                if quota_tracker is not None and used + size_bytes > quota_tracker.limit_bytes:
                    raise AudiobookJobError("audiobook_artifact_quota_exceeded", retryable=False)
                row = _create_named_audiobook_output(
                    collections_db, download_filename=download_filename, project_db_id=project_db_id,
                    type_=output_type, title=title, format_=format_, storage_path=normalized_path,
                    metadata_json=_merge_metadata_with_bytes(metadata_json, size_bytes),
                    job_id=job_id, connection=conn, retention_until=retention_until,
                )
                collections_db.update_audiobook_output_usage(size_bytes, connection=conn)
                if project_db_id is not None:
                    collections_db.create_audiobook_artifact(
                        project_id=project_db_id, artifact_type=OUTPUT_TO_ARTIFACT_TYPE[output_type],
                        format_=format_, output_id=row.id,
                        metadata_json=_link_metadata(row.metadata_json, normalized_path)
                        if job_id is not None else row.metadata_json,
                        connection=conn,
                    )
                if staged_link is not None:
                    staged_link.replace(destination)
                installed = True
            return row
    except (AudiobookJobError, DatabaseError, OSError):
        # A committed row owns its file even if the DB driver lost the commit acknowledgement.
        if installed or file_path == destination:
            with collections_db.transaction() as conn:
                collections_db.lock_audiobook_usage(conn)
                if job_id is None:
                    try:
                        collections_db.get_output_artifact_by_title(title, format_, connection=conn)
                    except KeyError:
                        destination.unlink(missing_ok=True)
                elif collections_db.find_audiobook_output(job_id, normalized_path, conn) is None:
                    destination.unlink(missing_ok=True)
        raise
    finally:
        if staged_link is not None:
            staged_link.unlink(missing_ok=True)
