#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.DB_Management.media_db.email_legacy_backfill import (
    repair_legacy_worker_messages,
    resolve_legacy_email_target,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run legacy email media -> normalized email backfill with resumable "
            "checkpoint state. Repairs messages from legacy_backfill_worker even "
            "when a previous retry advanced the checkpoint. Run offline with a backup."
        )
    )
    parser.add_argument(
        "--db-path",
        required=True,
        help="Path to the target Media DB (SQLite file).",
    )
    parser.add_argument(
        "--tenant-id",
        default=None,
        help=(
            "Select user:<ID> or org:<ID>. Inferred from the email Media rows or "
            "configured per-user path when unambiguous. For an unscoped legacy file, "
            "verify it belongs to a single owner before supplying that owner."
        ),
    )
    parser.add_argument(
        "--backfill-key",
        default="legacy_media_email",
        help="Checkpoint key namespace (default: legacy_media_email).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Rows per batch (default: 500).",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Cap new backfill batches. The initial repair covers all matching worker messages.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error("--batch-size and --max-batches must be positive.")
    db_path = Path(args.db_path).expanduser().resolve()
    try:
        target = resolve_legacy_email_target(db_path, args.tenant_id)
    except (ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))

    db = create_media_database(target.tenant_id, db_path=str(db_path))
    try:
        try:
            repaired = repair_legacy_worker_messages(db, target)
        except (ValueError, sqlite3.IntegrityError) as exc:
            parser.error(f"Legacy email repair rolled back. Check conflicting email identities. {exc}")
        result: dict[str, Any] = db.run_email_legacy_backfill_worker(
            batch_size=int(args.batch_size),
            tenant_id=target.tenant_id,
            target=target,
            backfill_key=str(args.backfill_key),
            max_batches=args.max_batches,
        )
        result["repaired"] = repaired
    finally:
        db.close_connection()

    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
