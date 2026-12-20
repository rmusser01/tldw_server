"""Bind managed Chatbook export bytes to the deletion state under which they were generated."""

from __future__ import annotations

import hashlib
import json
from io import BufferedIOBase
from pathlib import Path

from .ChaChaNotes_DB import CharactersRAGDB
from .notes_deletion_home import require_existing_product_owner, require_owner_notes_reads
from .notes_deletion_ledger import LedgerUnavailable


def epoch(product) -> str | None:
    """Compare content-free product reservations only after verifying their external authority."""
    if not isinstance(product, CharactersRAGDB):
        return None
    owner = str(product.owner_user_id)
    if not require_owner_notes_reads(owner):
        return None
    require_existing_product_owner(product)
    rows = product.get_connection().execute(
        "SELECT note_id,dataset_id,incarnation,purge_id FROM notes_purged_identities "
        "WHERE owner_user_id=? ORDER BY note_id",
        (owner,),
    )
    digest = hashlib.sha256()
    found = False
    for row in rows.fetchall():
        found = True
        ids = [row[key] for key in ("note_id", "dataset_id", "incarnation", "purge_id")]
        digest.update(json.dumps(ids, separators=(",", ":")).encode())
    return digest.hexdigest() if found else None


def owner_epoch(owner_id: str) -> str | None:
    """Read the current Notes generation before serving a cache or a saved checkpoint."""
    if not require_owner_notes_reads(owner_id):
        return None
    from .notes_purge_cleanup import _product_for

    return epoch(_product_for(owner_id))


def finish_export(product, path: Path, started: str | None) -> None:
    """Record the exact completed bytes only when their generation stayed under one watermark."""
    current = epoch(product)
    if started != current:
        raise LedgerUnavailable("Notes changed during archive generation")
    if current is not None:
        with path.open("rb") as archive:
            digest = hashlib.file_digest(archive, "sha256").hexdigest()
        with product.transaction() as conn:
            conn.execute(
                "INSERT INTO notes_purge_export_receipts(owner_user_id,archive_digest,epoch) VALUES(?,?,?) "
                "ON CONFLICT(owner_user_id,archive_digest) DO UPDATE SET epoch=excluded.epoch",
                (str(product.owner_user_id), digest, current),
            )


def verify_download(product, archive: BufferedIOBase) -> bool:
    """Verify the already-open file descriptor that will be served. Unverified archives stay private."""
    current = epoch(product)
    if current is None:
        return False
    digest = hashlib.file_digest(archive, "sha256").hexdigest()
    archive.seek(0)
    row = (
        product.get_connection()
        .execute(
            "SELECT 1 FROM notes_purge_export_receipts WHERE owner_user_id=? AND archive_digest=? AND epoch=?",
            (str(product.owner_user_id), digest, current),
        )
        .fetchone()
    )
    if not row:
        raise LedgerUnavailable("Archive predates the current Notes deletion state; generate a new export")
    return True
