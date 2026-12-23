"""Admit an audio continuation inside its source stage's native completion transaction."""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypedDict

from tldw_Server_API.app.core.config_sections.jobs import jobs_counters_enabled

from .operations.contracts import AdmissionResult, CreateJobCommand
from .operations.postgres.admission import create_job_admission as postgres_admit
from .operations.sqlite.admission import create_job_admission as sqlite_admit

if TYPE_CHECKING:
    from .manager import JobManager

class _AdmissionArgs(TypedDict):
    command: CreateJobCommand
    uuid_value: str
    now: datetime
    max_queued_quota: int
    submits_per_minute_quota: int
    counters_enabled: bool
    join_transaction: bool


_NEXT = {
    "audio_download": ("audio_convert",),
    "audio_convert": ("audio_transcribe",),
    "audio_transcribe": ("audio_chunk", "audio_analyze", "audio_store"),
    "audio_chunk": ("audio_analyze", "audio_store"),
    "audio_analyze": ("audio_store",),
}


@dataclass
class AudioStageSuccessor:
    """The successor of one UUID-locked audio stage. No writes on terminal replay."""

    queue: str
    job_type: str
    payload: dict[str, Any]
    owner: str
    row: dict[str, Any] | None = field(default=None, init=False)
    admission: AdmissionResult | None = field(default=None, init=False)

    def resolve(self, manager: JobManager, conn: Any, executor: Any, parent: dict[str, Any], *, replay: bool) -> None:
        """Reuse the committed successor or stage its admission before the parent's commit."""
        if parent["domain"] != "audio" or parent["owner_user_id"] != self.owner:
            raise ValueError("Audio handoff does not match the source owner or domain")
        kinds = _NEXT.get(parent["job_type"], ())
        if not kinds:
            raise ValueError("Audio stage has no successor")
        if self.job_type not in kinds or self.queue not in (
            ("default", "transcribe") if self.job_type == "audio_transcribe" else ("default",)
        ):
            raise ValueError("Invalid audio stage transition")
        pg = manager.backend == "postgres"
        placeholder = "%s" if pg else "?"
        source_uuid = str(parent["uuid"])
        child_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"tldw:audio-stage:{source_uuid}"))
        fields = "id, uuid, domain, queue, job_type, owner_user_id, batch_group"
        exact = f"uuid={placeholder} AND domain='audio' AND owner_user_id={placeholder}"
        for table in ("jobs", "jobs_archive"):
            cursor = executor.execute(
                f"SELECT {fields}, idempotency_key FROM {table} WHERE {exact}",  # nosec B608 - fixed identifiers; bound UUID and owner.
                (child_uuid, self.owner),
            )
            row = cursor.fetchone()
            if row is not None:
                row = dict(row)
                if (
                    row.pop("idempotency_key") != f"audio-stage:{source_uuid}"
                    or row["batch_group"] != parent["batch_group"]
                    or row["job_type"] not in kinds
                    or row["queue"]
                    not in (("default", "transcribe") if row["job_type"] == "audio_transcribe" else ("default",))
                ):
                    raise ValueError("Audio handoff encountered a conflicting successor identity")
                self.row = row
                return

        # Older workers admitted the child before acknowledging its parent. The
        # batch and creation time guard the integer-key lookup against ID reuse.
        equal = "IS NOT DISTINCT FROM" if pg else "IS"
        for kind in kinds:
            key = f"audio-stage:{parent['id']}:{kind}"
            for table in ("jobs", "jobs_archive"):
                cursor = executor.execute(
                    f"SELECT {fields} FROM {table} WHERE domain='audio' AND job_type={placeholder} "  # nosec B608
                    f"AND owner_user_id={placeholder} AND idempotency_key={placeholder} "
                    f"AND batch_group {equal} {placeholder} AND created_at >= {placeholder} AND id > {placeholder} "
                    "AND (queue='default' OR (queue='transcribe' AND job_type='audio_transcribe')) "
                    "ORDER BY id LIMIT 1",
                    (kind, self.owner, key, parent["batch_group"], parent["created_at"], parent["id"]),
                )
                row = cursor.fetchone()
                if row is not None:
                    self.row = dict(row)
                    return
        if replay:
            return
        command = CreateJobCommand(
            domain="audio",
            queue=self.queue,
            job_type=self.job_type,
            payload=self.payload,
            owner_user_id=self.owner,
            batch_group=parent["batch_group"],
            priority=5,
            idempotency_key=f"audio-stage:{source_uuid}",
            request_id=parent["request_id"],
            trace_id=parent["trace_id"],
        )
        prepared = manager._prepare_job_admission(command, fair_share_exempt=True)
        if isinstance(prepared, AdmissionResult):
            manager._map_admission_result(prepared)
            raise ValueError("Audio successor admission did not produce a command")
        command, refusal = prepared
        if refusal is not None:
            raise refusal
        args: _AdmissionArgs = {
            "command": command,
            "uuid_value": child_uuid,
            "now": manager._clock.now_utc(),
            "max_queued_quota": 0,
            "submits_per_minute_quota": 0,
            "counters_enabled": jobs_counters_enabled(),
            "join_transaction": True,
        }
        admitted = postgres_admit(conn, lambda _: nullcontext(executor), **args) if pg else sqlite_admit(conn, **args)
        if not isinstance(admitted, AdmissionResult):
            raise RuntimeError("Audio successors require ordinary job admission")
        child = manager._map_admission_result(admitted)
        if str(child.get("uuid")) != child_uuid:
            raise ValueError("Audio handoff encountered a conflicting successor identity")
        self.row = {name: child[name] for name in fields.split(", ")}
        self.admission = admitted
