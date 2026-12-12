"""Bounded redaction of managed Chatbook import copies in the owner ChaCha store."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.Chatbooks.import_media_inventory import (
    CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY,
    HYDRATION_COPIES_KEY,
    HYDRATION_MEDIA_METADATA_KEY,
    HYDRATION_MEDIA_RETIREMENT_KEY,
    MAX_OBSERVED_MEDIA,
    OPENWEBUI_MEDIA_INVENTORY_KEY,
    proves_independent_archive_restore,
    proves_local_media_import,
    read_hydration_cleanup_copies,
)
from tldw_Server_API.app.core.Chatbooks.managed_import_uploads import (
    MANAGED_IMPORT_PREFIX,
    MANAGED_UPLOAD_KEY,
    RETIRED_UPLOAD_ROOT_KEY,
    UPLOAD_STAGING_KIND,
    ManagedImportDirectory,
    ManagedImportUpload,
    managed_import_directory,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.repositories.hydration_media_cleanup import (
    RetainedHydrationMetadataProof,
)

from .native_ownership_types import NativeAdmission, decode_native_admission, encode_native_admission

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chatbooks.hydration_media_storage import HydrationMediaCopy
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


_UNQUALIFIED = "native_erasure_import_copy_unqualified"
_EXTERNAL_UNQUALIFIED = "native_erasure_import_external_copy_unqualified"
_ACTIVE_STATES = frozenset({"pending", "validating", "in_progress"})
_TERMINAL_STATES = frozenset({"cancelled", "completed", "failed"})
_RESIDUALS_SQL = (
    "FROM import_jobs WHERE user_id=? AND (metadata IS NULL OR "
    "(metadata NOT IN (?,?) AND (?=0 OR substr(metadata,1,?)<>?)) OR error_message IS NOT NULL "
    "OR COALESCE(conflicts, '[]') <> '[]' OR COALESCE(warnings, '[]') <> '[]' "
    "OR status IS NULL OR status NOT IN ('cancelled','completed','failed') "
    "OR substr(chatbook_path,1,5)='temp/' OR substr(chatbook_path,1,7)='import/')"
)


@dataclass(frozen=True)
class HydrationMediaCleanup:
    """An observed ImportJob row and the copies its claim created."""

    job_id: str
    raw: str
    copies: tuple[HydrationMediaCopy, ...]
    metadata_proofs: dict[str, RetainedHydrationMetadataProof] | None


def _import_table(db: CharactersRAGDB, client_id: str, *, conn: Any) -> bool:
    """Qualify the lazily created import relation on the owner's scoped connection."""
    if db.client_id != client_id or db.owner_user_id != client_id:
        raise ValueError(_UNQUALIFIED)
    if db.backend_type == BackendType.POSTGRESQL:
        row = conn.execute(
            "SELECT c.relkind='r' AND n.nspname=pg_catalog.current_schema() AS valid "
            "FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace "
            "WHERE c.oid=pg_catalog.to_regclass('import_jobs')"
        ).fetchone()
    else:
        if conn.execute(
            "SELECT 1 FROM temp.sqlite_master WHERE name COLLATE NOCASE='import_jobs' LIMIT 1"
        ).fetchone() is not None:
            raise ValueError(_UNQUALIFIED)
        row = conn.execute(
            "SELECT type='table' AS valid FROM main.sqlite_master WHERE name COLLATE NOCASE='import_jobs'"
        ).fetchone()
    if row is None:
        return False
    if not row["valid"]:
        raise ValueError(_UNQUALIFIED)
    return True


def _reservation_metadata(admission: NativeAdmission, upload: ManagedImportUpload) -> str:
    return execution_json({
        "acceptance_kind": UPLOAD_STAGING_KIND,
        "chat_write_admission": encode_native_admission(admission),
        MANAGED_UPLOAD_KEY: upload.to_metadata(),
    })


def reserve_import_upload(
    db: CharactersRAGDB, admission: NativeAdmission, upload: ManagedImportUpload, *, conn: Any,
) -> None:
    """Record the original staging location before creating its slot."""
    if upload.bound or not _import_table(db, admission.client_id, conn=conn):
        raise ValueError(_UNQUALIFIED)
    conn.execute(
        "INSERT INTO import_jobs (job_id,user_id,status,chatbook_path,created_at,metadata,history_hidden) "
        "VALUES (?,?,'staging',?,CURRENT_TIMESTAMP,?,TRUE)",
        (upload.staging_job_id, admission.client_id, upload.token, _reservation_metadata(admission, upload)),
    )


def bind_import_upload_reservation(
    admission: NativeAdmission, unbound: ManagedImportUpload, upload: ManagedImportUpload, *, conn: Any,
) -> None:
    """Bind the empty slot and source inode before any upload bytes are written."""
    if (
        unbound.bound or not upload.bound or unbound.name != upload.name or unbound.directory != upload.directory
        or unbound.source_format != upload.source_format or upload.file[1] != 0
    ):
        raise ValueError(_UNQUALIFIED)
    if conn.execute(
        "UPDATE import_jobs SET metadata=? WHERE job_id=? AND user_id=? AND chatbook_path=? "
        "AND status='staging' AND history_hidden AND metadata=?",
        (
            _reservation_metadata(admission, upload), upload.staging_job_id, admission.client_id,
            upload.token, _reservation_metadata(admission, unbound),
        ),
    ).rowcount != 1:
        raise ValueError(_UNQUALIFIED)


def _decode_upload_reservation(
    raw: Any, client_id: str, source: str,
) -> tuple[NativeAdmission, ManagedImportUpload]:
    if not isinstance(raw, str) or len(raw) > 65536:
        raise ValueError(_UNQUALIFIED)
    try:
        metadata = json.loads(raw)
        if metadata["acceptance_kind"] != UPLOAD_STAGING_KIND:
            raise ValueError
        original = decode_native_admission(metadata["chat_write_admission"], expected_client_id=client_id)
        upload = ManagedImportUpload.from_metadata(metadata[MANAGED_UPLOAD_KEY], token=source, allow_unbound=True)
    except (KeyError, RecursionError, TypeError, ValueError):
        raise ValueError(_UNQUALIFIED) from None
    return original, upload


def _upload_reservation(
    admission: NativeAdmission, upload: ManagedImportUpload, *, conn: Any,
) -> tuple[ManagedImportUpload, str] | None:
    row = conn.execute(
        "SELECT metadata FROM import_jobs WHERE job_id=? AND user_id=? AND chatbook_path=? "
        "AND status='staging' AND history_hidden",
        (upload.staging_job_id, admission.client_id, upload.token),
    ).fetchone()
    if row is None:
        return None
    raw = row["metadata"]
    original, reserved = _decode_upload_reservation(raw, admission.client_id, upload.token)
    if original != admission or not reserved.same_slot(upload):
        raise ValueError(_UNQUALIFIED)
    return reserved, raw


def require_import_upload_reservation(
    db: CharactersRAGDB, admission: NativeAdmission, upload: ManagedImportUpload, *, conn: Any,
) -> tuple[ManagedImportUpload, str]:
    """Require the exact private reservation under the caller's owner lock."""
    if not _import_table(db, admission.client_id, conn=conn):
        raise ValueError(_UNQUALIFIED)
    original = _upload_reservation(admission, upload, conn=conn)
    if original is None:
        raise ValueError(_UNQUALIFIED)
    return original


def _delete_upload_reservation(
    admission: NativeAdmission, upload: ManagedImportUpload, metadata: str, *, conn: Any,
) -> None:
    if conn.execute(
        "DELETE FROM import_jobs WHERE job_id=? AND user_id=? AND chatbook_path=? "
        "AND status='staging' AND history_hidden AND metadata=?",
        (upload.staging_job_id, admission.client_id, upload.token, metadata),
    ).rowcount != 1:
        raise ValueError(_UNQUALIFIED)


def consume_import_upload_reservation(
    db: CharactersRAGDB, admission: NativeAdmission, upload: ManagedImportUpload, *, conn: Any,
) -> None:
    """Transfer a private reservation to the accepted job in the same transaction."""
    original = require_import_upload_reservation(db, admission, upload, conn=conn)
    _delete_upload_reservation(admission, upload, original[1], conn=conn)


def discard_unaccepted_import_upload(
    db: CharactersRAGDB, admission: NativeAdmission, upload: ManagedImportUpload,
) -> int:
    """Settle a private reservation that never became a visible import job."""
    with db.transaction(preserve_existing=True) as conn:
        owner = db.native_owners.lock(admission.client_id, create=False, conn=conn)
        if (
            owner["owner_namespace_id"] != admission.owner_namespace_id
            or owner["admission_epoch"] < admission.epoch
            or not _import_table(db, admission.client_id, conn=conn)
        ):
            raise ValueError(_UNQUALIFIED)
        original = _upload_reservation(admission, upload, conn=conn)
        if original is None:
            return 0
        if conn.execute(
            "SELECT 1 FROM import_jobs WHERE user_id=? AND chatbook_path=? AND job_id<>? LIMIT 1",
            (admission.client_id, upload.token, upload.staging_job_id),
        ).fetchone() is not None:
            raise ValueError(_UNQUALIFIED)
        with managed_import_directory(admission.client_id) as directory:
            if directory is None:
                raise ValueError(_EXTERNAL_UNQUALIFIED)
            removed = directory.remove(original[0], partial=True)
        _delete_upload_reservation(admission, upload, original[1], conn=conn)
        return removed


def cleanup_stale_import_uploads(db: CharactersRAGDB, *, cutoff: str, limit: int) -> int:
    """Retry a bounded batch of expired private staging receipts."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    with db.transaction(preserve_existing=True) as conn:
        if not _import_table(db, db.client_id, conn=conn):
            return 0
        rows = conn.execute(
            "SELECT job_id,chatbook_path,metadata FROM import_jobs WHERE user_id=? "
            "AND status='staging' AND history_hidden AND created_at<? ORDER BY created_at,job_id LIMIT ?",
            (db.client_id, cutoff, max(1, min(1000, limit))),
        ).fetchall()
    removed = 0
    for row in rows:
        try:
            original, upload = _decode_upload_reservation(row["metadata"], db.client_id, row["chatbook_path"])
            if row["job_id"] == upload.staging_job_id:
                removed += discard_unaccepted_import_upload(db, original, upload)
        except (CharactersRAGDBError, ValueError):
            logger.debug("Stale managed import staging could not be settled")
    return removed


def _require_local_copy_scope(
    row: Any, metadata: dict[str, Any], admission: NativeAdmission, *, managed: bool,
) -> None:
    """Qualify active local work without counting unproved external copies as erased."""
    status = row["status"]
    kind = metadata.get("acceptance_kind")
    if kind is None and "import_parameters" in metadata:
        kind = "import"
    if kind is None and "hydration_parameters" in metadata:
        kind = "openwebui_attachment_hydration"
    unstarted = row["started_at"] is None and (
        status == "pending" or (managed and status in ("cancelled", "failed") and "claim_lease_id" not in metadata)
    )
    inventory_key = None
    archive_media_disabled = False
    if kind == "import":
        parameters = metadata.get("import_parameters")
        if not isinstance(parameters, dict) or parameters.get("source_format") not in (
            "chatbook", "openwebui_json", "openwebui_db",
        ):
            raise ValueError(_UNQUALIFIED)
        source = row["chatbook_path"]
        if parameters.get("file_token") != source:
            raise ValueError(_UNQUALIFIED)
        if parameters["source_format"] == "chatbook":
            archive_media_disabled = (
                parameters.get("import_media") is False and parameters.get("import_embeddings") is False
            )
            if not archive_media_disabled or CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY in metadata:
                inventory_key = CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY
    elif kind == "openwebui_attachment_hydration":
        inventory_key = OPENWEBUI_MEDIA_INVENTORY_KEY
    elif kind is not None or status not in _TERMINAL_STATES:
        raise ValueError(_UNQUALIFIED)
    if inventory_key is not None and not unstarted:
        completed = status == "completed" and row["started_at"] is not None and metadata.get("acceptance_kind") == kind
        if (
            completed and row["completed_at"] is not None and inventory_key == CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY
            and proves_independent_archive_restore(metadata, job_id=row["job_id"], admission=admission)
        ):
            return
        if (
            (not archive_media_disabled and not completed)
            or not proves_local_media_import(
                metadata, inventory_key=inventory_key, job_id=row["job_id"], admission=admission,
            )
        ):
            raise ValueError(_EXTERNAL_UNQUALIFIED)


def _terminals(subject: FrozenChatSubject, directory: ManagedImportDirectory | None) -> tuple[str, str]:
    marker = {"chat_erasure_terminal": subject.owner_namespace_id}
    terminal = execution_json(marker)
    if directory is None:
        return terminal, terminal
    return terminal, execution_json({**marker, RETIRED_UPLOAD_ROOT_KEY: list(directory.identity)})


def _hydration_retirement_prefix(subject: FrozenChatSubject) -> str:
    terminal, _ = _terminals(subject, None)
    return terminal[:-1] + ',"' + HYDRATION_MEDIA_RETIREMENT_KEY + '":'


def _residual_parameters(
    subject: FrozenChatSubject, directory: ManagedImportDirectory | None, *, allow_hydration_retirements: bool,
) -> tuple[str, str, str, int, int, str]:
    prefix = _hydration_retirement_prefix(subject)
    return subject.client_id, *_terminals(subject, directory), int(allow_hydration_retirements), len(prefix), prefix


def _require_closed_import_owner(
    db: CharactersRAGDB, subject: FrozenChatSubject, closed_epoch: int, *, conn: Any,
) -> None:
    owner = db.native_owners.lock(subject.client_id, create=False, conn=conn)
    if (
        owner["owner_namespace_id"] != subject.owner_namespace_id
        or owner["state"] != "erasing" or owner["admission_epoch"] != closed_epoch
    ):
        raise ValueError(_UNQUALIFIED)


def next_hydration_media_cleanup(
    db: CharactersRAGDB, subject: FrozenChatSubject, *, closed_epoch: int, conn: Any,
) -> HydrationMediaCleanup | None:
    """Read one closed-epoch candidate before taking a separate MediaDB checkout."""
    if db.backend_type != BackendType.SQLITE or not _import_table(db, subject.client_id, conn=conn):
        return None
    row = conn.execute(
        "SELECT job_id,metadata FROM import_jobs WHERE user_id=? AND status='completed' AND chatbook_path='' "
        "AND started_at IS NOT NULL AND completed_at IS NOT NULL AND "
        "CASE WHEN json_valid(metadata) THEN json_extract(metadata,'$.acceptance_kind')=? "
        "AND json_type(metadata,?) IS NOT NULL ELSE 0 END ORDER BY job_id LIMIT 1",
        (subject.client_id, "openwebui_attachment_hydration", f"$.{OPENWEBUI_MEDIA_INVENTORY_KEY}.{HYDRATION_COPIES_KEY}"),
    ).fetchone()
    if row is None:
        return None
    _require_closed_import_owner(db, subject, closed_epoch, conn=conn)
    raw = row["metadata"]
    try:
        if not isinstance(raw, str) or len(raw) > 65536:
            raise ValueError
        metadata = json.loads(raw)
        admission = decode_native_admission(metadata["chat_write_admission"], expected_client_id=subject.client_id)
        if (
            admission.owner_namespace_id != subject.owner_namespace_id or admission.epoch >= closed_epoch
            or metadata.get("acceptance_kind") != "openwebui_attachment_hydration" or MANAGED_UPLOAD_KEY in metadata
        ):
            raise ValueError
        copies = read_hydration_cleanup_copies(metadata, job_id=row["job_id"], admission=admission)
        metadata_proofs = None
        if HYDRATION_MEDIA_METADATA_KEY in metadata:
            prepared = dict(metadata[HYDRATION_MEDIA_METADATA_KEY])
            digest = prepared.pop("digest", None)
            if (
                prepared.keys() != {"closed_epoch", "metadata_proofs"}
                or type(prepared["closed_epoch"]) is not int or prepared["closed_epoch"] != closed_epoch
                or digest != _hydration_metadata_digest(subject, row["job_id"], copies, prepared)
            ):
                raise ValueError
            metadata_proofs = _read_hydration_metadata_proofs(prepared["metadata_proofs"], copies)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ValueError(_EXTERNAL_UNQUALIFIED) from None
    return HydrationMediaCleanup(row["job_id"], raw, copies, metadata_proofs)


def _read_hydration_metadata_proofs(
    raw: Any, copies: tuple[HydrationMediaCopy, ...],
) -> dict[str, RetainedHydrationMetadataProof]:
    if type(raw) is not dict or not raw or not raw.keys() <= {copy.identities[0] for copy in copies}:
        raise ValueError(_UNQUALIFIED)
    return {uid: RetainedHydrationMetadataProof.from_metadata(proof) for uid, proof in raw.items()}


def _hydration_metadata_digest(
    subject: FrozenChatSubject, job_id: str, copies: tuple[HydrationMediaCopy, ...], proof: dict[str, Any],
) -> str:
    return _retirement_digest(subject, job_id, {**proof, "copies": [copy.to_metadata() for copy in copies]})


def prepare_hydration_media_cleanup(
    db: CharactersRAGDB, subject: FrozenChatSubject, cleanup: HydrationMediaCleanup,
    metadata_proofs: dict[str, RetainedHydrationMetadataProof], *, closed_epoch: int, conn: Any,
) -> None:
    """Persist the expected history and provenance before changing MediaDB."""
    _require_closed_import_owner(db, subject, closed_epoch, conn=conn)
    metadata = json.loads(cleanup.raw)
    prior = cleanup.metadata_proofs or {}
    if prior.keys() & metadata_proofs.keys():
        raise ValueError(_UNQUALIFIED)
    proofs = {**prior, **metadata_proofs}
    proof = {
        "closed_epoch": closed_epoch, "metadata_proofs": {uid: item.to_metadata() for uid, item in proofs.items()},
    }
    metadata[HYDRATION_MEDIA_METADATA_KEY] = {
        **proof, "digest": _hydration_metadata_digest(subject, cleanup.job_id, cleanup.copies, proof),
    }
    prepared = execution_json(metadata)
    if len(prepared) > 65536 or conn.execute(
        "UPDATE import_jobs SET metadata=? "
        "WHERE user_id=? AND job_id=? AND status='completed' AND chatbook_path='' AND metadata=?",
        (prepared, subject.client_id, cleanup.job_id, cleanup.raw),
    ).rowcount != 1:
        raise ValueError(_UNQUALIFIED)


def acknowledge_hydration_media_cleanup(
    db: CharactersRAGDB, subject: FrozenChatSubject, cleanup: HydrationMediaCleanup, *, closed_epoch: int, conn: Any,
) -> None:
    """Replace the exact acceptance with the proof needed at verification and reopen."""
    _require_closed_import_owner(db, subject, closed_epoch, conn=conn)
    proof = {"closed_epoch": closed_epoch, "copies": [copy.to_metadata() for copy in cleanup.copies]}
    if cleanup.metadata_proofs is not None:
        proof["metadata_proofs"] = {uid: item.to_metadata() for uid, item in cleanup.metadata_proofs.items()}
    marker = execution_json({
        "chat_erasure_terminal": subject.owner_namespace_id,
        HYDRATION_MEDIA_RETIREMENT_KEY: {**proof, "digest": _retirement_digest(subject, cleanup.job_id, proof)},
    })
    if conn.execute(
        "UPDATE import_jobs SET metadata=?, error_message=NULL, conflicts='[]', warnings='[]' "
        "WHERE user_id=? AND job_id=? AND status='completed' AND chatbook_path='' AND metadata=?",
        (marker, subject.client_id, cleanup.job_id, cleanup.raw),
    ).rowcount != 1:
        raise ValueError(_UNQUALIFIED)


def _retirement_digest(subject: FrozenChatSubject, job_id: str, proof: dict[str, Any]) -> str:
    return hashlib.sha256(execution_json([subject.owner_namespace_id, job_id, proof]).encode("utf-8")).hexdigest()


def hydration_media_retirements(
    db: CharactersRAGDB, subject: FrozenChatSubject, *, closed_epoch: int, after: str, limit: int, conn: Any,
) -> tuple[HydrationMediaCleanup, ...]:
    """Read bounded original-store evidence while the corresponding epoch is closed."""
    from tldw_Server_API.app.core.Chatbooks.hydration_media_storage import HydrationMediaCopy

    if not _import_table(db, subject.client_id, conn=conn):
        return ()
    prefix = _hydration_retirement_prefix(subject)
    rows = conn.execute(
        "SELECT job_id,status,chatbook_path,metadata FROM import_jobs WHERE user_id=? AND job_id>? AND substr(metadata,1,?)=? "
        "ORDER BY job_id LIMIT ?",
        (subject.client_id, after, len(prefix), prefix, limit),
    ).fetchall()
    checked = []
    for row in rows:
        try:
            raw = row["metadata"]
            if len(raw) > 65536 or row["status"] != "completed" or row["chatbook_path"] != "":
                raise ValueError
            metadata = json.loads(raw)
            proof = dict(metadata[HYDRATION_MEDIA_RETIREMENT_KEY])
            digest = proof.pop("digest", None)
            if (
                metadata.keys() != {"chat_erasure_terminal", HYDRATION_MEDIA_RETIREMENT_KEY}
                or proof.keys() - {"metadata_proofs"} != {"closed_epoch", "copies"}
                or type(proof["closed_epoch"]) is not int
                or proof["closed_epoch"] != closed_epoch or execution_json(metadata) != raw
                or type(proof["copies"]) is not list or not 1 <= len(proof["copies"]) <= MAX_OBSERVED_MEDIA
                or digest != _retirement_digest(subject, row["job_id"], proof)
            ):
                raise ValueError
            copies = tuple(HydrationMediaCopy.from_metadata(copy) for copy in proof["copies"])
            metadata_proofs = (
                _read_hydration_metadata_proofs(proof["metadata_proofs"], copies) if "metadata_proofs" in proof else None
            )
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            raise ValueError(_UNQUALIFIED) from None
        checked.append(HydrationMediaCleanup(row["job_id"], raw, copies, metadata_proofs))
    return tuple(checked)


def clear_hydration_media_retirements(db: CharactersRAGDB, subject: FrozenChatSubject, *, conn: Any) -> None:
    """Discard verified slot evidence with the owner reopen transaction."""
    if _import_table(db, subject.client_id, conn=conn):
        prefix = _hydration_retirement_prefix(subject)
        terminal, _ = _terminals(subject, None)
        conn.execute(
            "UPDATE import_jobs SET metadata=? WHERE user_id=? AND substr(metadata,1,?)=?",
            (terminal, subject.client_id, len(prefix), prefix),
        )


def record_hydration_embedding_posts(
    subject: FrozenChatSubject, retirements: tuple[HydrationMediaCleanup, ...],
    expected_posts: dict[str, str], *, conn: Any,
) -> None:
    """Bind the expected catalog post-images to the exact closed retirement receipts."""
    recorded = set()
    for cleanup in retirements:
        metadata = json.loads(cleanup.raw)
        receipt = metadata[HYDRATION_MEDIA_RETIREMENT_KEY]
        proofs = receipt.get("metadata_proofs", {})
        targets = expected_posts.keys() & proofs.keys()
        if not targets:
            continue
        for uid in targets:
            proof = proofs[uid]
            if "embedding" not in proof or "embedding_after" in proof:
                raise ValueError(_UNQUALIFIED)
            proof["embedding_after"] = expected_posts[uid]
        recorded.update(targets)
        del receipt["digest"]
        receipt["digest"] = _retirement_digest(subject, cleanup.job_id, receipt)
        updated = execution_json(metadata)
        if len(updated) > 65536 or conn.execute(
            "UPDATE import_jobs SET metadata=? WHERE user_id=? AND job_id=? AND status='completed' "
            "AND chatbook_path='' AND metadata=?",
            (updated, subject.client_id, cleanup.job_id, cleanup.raw),
        ).rowcount != 1:
            raise ValueError(_UNQUALIFIED)
    if recorded != expected_posts.keys():
        raise ValueError(_UNQUALIFIED)


def require_hydration_retirements_unchanged(
    subject: FrozenChatSubject, expected: tuple[HydrationMediaCleanup, ...], *, conn: Any,
) -> None:
    """Check the exact receipts at the local transition held by the MediaDB guard."""
    for cleanup in expected:
        if conn.execute(
            "SELECT 1 FROM import_jobs WHERE user_id=? AND job_id=? AND status='completed' "
            "AND chatbook_path='' AND metadata=?",
            (subject.client_id, cleanup.job_id, cleanup.raw),
        ).fetchone() is None:
            raise ValueError(_UNQUALIFIED)


def redact_import_chat_payloads(
    db: CharactersRAGDB, subject: FrozenChatSubject, *, closed_epoch: int, limit: int, conn: Any,
    allow_hydration_retirements: bool = False,
) -> int:
    """Retire qualified local import copies under the caller's closed owner lock."""
    if (
        not isinstance(subject, FrozenChatSubject)
        or type(limit) is not int or not 1 <= limit <= 1000 or type(closed_epoch) is not int or closed_epoch < 1
    ):
        raise ValueError(_UNQUALIFIED)
    table = _import_table(db, subject.client_id, conn=conn)
    with managed_import_directory(subject.client_id) as directory:
        count = _redact_import_rows(
            db, subject, closed_epoch, limit, directory, conn, allow_hydration_retirements=allow_hydration_retirements,
        ) if table else 0
        if count == 0 and directory is not None:
            directory.require_empty()
        return count


def _redact_import_rows(
    db: CharactersRAGDB, subject: FrozenChatSubject, closed_epoch: int, limit: int,
    directory: ManagedImportDirectory | None, conn: Any, *, allow_hydration_retirements: bool,
) -> int:
    terminal, managed_terminal = _terminals(subject, directory)
    rows = conn.execute(
        "SELECT job_id,status,started_at,completed_at,chatbook_path,metadata " + _RESIDUALS_SQL  # nosec B608
        + " ORDER BY job_id LIMIT ?",
        (*_residual_parameters(subject, directory, allow_hydration_retirements=allow_hydration_retirements), limit),
    ).fetchall()
    changes = []
    for row in rows:
        source = row["chatbook_path"]
        staging = row["status"] == "staging"
        managed = isinstance(source, str) and source.startswith(MANAGED_IMPORT_PREFIX)
        if isinstance(source, str) and source.startswith(("temp/", "import/")) and not managed:
            raise ValueError(_EXTERNAL_UNQUALIFIED)
        try:
            raw = row["metadata"]
            if (
                (not staging and row["status"] not in _ACTIVE_STATES | _TERMINAL_STATES)
                or type(raw) is not str or len(raw) > 65536
            ):
                raise ValueError
            metadata = json.loads(raw)
            original = decode_native_admission(
                metadata["chat_write_admission"], expected_client_id=subject.client_id,
            )
            if original.owner_namespace_id != subject.owner_namespace_id or original.epoch >= closed_epoch:
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(_UNQUALIFIED) from None
        if not staging:
            _require_local_copy_scope(row, metadata, original, managed=managed)
        status = "cancelled" if staging or row["status"] in _ACTIVE_STATES else row["status"]
        staged = None
        if managed:
            kind = UPLOAD_STAGING_KIND if staging else "import"
            if directory is None or metadata.get("acceptance_kind") != kind or MANAGED_UPLOAD_KEY not in metadata:
                raise ValueError(_EXTERNAL_UNQUALIFIED)
            upload = ManagedImportUpload.from_metadata(metadata[MANAGED_UPLOAD_KEY], token=source, allow_unbound=staging)
            if staging:
                if row["job_id"] != upload.staging_job_id or _upload_reservation(original, upload, conn=conn) is None:
                    raise ValueError(_UNQUALIFIED)
            elif metadata["import_parameters"]["source_format"] != upload.source_format:
                raise ValueError(_UNQUALIFIED)
            staged = directory, upload
        elif staging or MANAGED_UPLOAD_KEY in metadata:
            raise ValueError(_UNQUALIFIED)
        changes.append((row, staged, status, source, raw, staging))
    if any(staged is not None for _, staged, _, _, _, _ in changes):
        _require_closed_import_owner(db, subject, closed_epoch, conn=conn)
    for row, staged, status, source, raw, staging in changes:
        marker, retained_source = terminal, source
        if staged is not None:
            directory, upload = staged
            directory.remove(upload, partial=staging)
            marker, retained_source = managed_terminal, ""
        changed = conn.execute(
            "UPDATE import_jobs SET completed_at=CASE WHEN status IN ('staging','pending','validating','in_progress') "
            "THEN COALESCE(completed_at,CURRENT_TIMESTAMP) ELSE completed_at END, status=?, metadata=?, chatbook_path=?, "
            "error_message=NULL, conflicts='[]', warnings='[]' "
            "WHERE user_id=? AND job_id=? AND metadata=? AND status=? AND chatbook_path=?",
            (status, marker, retained_source, subject.client_id, row["job_id"], raw, row["status"], source),
        ).rowcount
        if changed != 1:
            raise ValueError(_UNQUALIFIED)
    return len(changes)


def verify_import_chat_payloads_erased(
    db: CharactersRAGDB, subject: FrozenChatSubject, *, conn: Any, allow_hydration_retirements: bool = False,
) -> None:
    """Reject residual import copies or unreadable authority before publishing completion."""
    if not isinstance(subject, FrozenChatSubject):
        raise ValueError(_UNQUALIFIED)
    table = _import_table(db, subject.client_id, conn=conn)
    with managed_import_directory(subject.client_id) as directory:
        if table and conn.execute(
            "SELECT 1 " + _RESIDUALS_SQL + " LIMIT 1",  # nosec B608
            _residual_parameters(subject, directory, allow_hydration_retirements=allow_hydration_retirements),
        ).fetchone() is not None:
            raise ValueError("native_erasure_import_copy_incomplete")
        if directory is not None:
            directory.require_empty()
