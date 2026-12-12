#!/usr/bin/env python3
"""Backfill tool calls in existing, owner-bound SQLite ChaCha stores.

Stop the deployment's chat writers and finish their queued work before running.
Pass --confirm-drained to acknowledge that the deployment is drained. The
optional --db and --base-dir must target the configured per-user SQLite paths.
"""

import argparse
import re
import sqlite3
from pathlib import Path

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths


def process_db(db_path: Path, client_id: str, strip_inline: bool) -> None:
    """Accept fresh maintenance for one configured owner before scanning."""
    db = CharactersRAGDB.open_existing_sqlite_for_owner(db_path, client_id)
    try:
        admission = db.capture_chat_write_admission()
        stats = db.backfill_tool_calls_from_inline(strip_inline=strip_inline, admission=admission)
    finally:
        db.close_all_connections()
    print(f"{db_path}: scanned={stats['scanned']} matched={stats['matched']} "
          f"backfilled={stats['backfilled']} stripped={stats['stripped']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill ChaCha message tool calls from inline markers")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--base-dir", type=Path, help="Configured per-user database directory")
    targets.add_argument("--db", type=Path, help="One configured owner's ChaChaNotes.db")
    parser.add_argument("--strip-inline", action="store_true", help="Remove successfully backfilled inline markers")
    parser.add_argument("--confirm-drained", action="store_true", help="Confirm that chat writers and queued work have drained")
    args = parser.parse_args()
    if not args.confirm_drained:
        parser.error("--confirm-drained is required")

    base = DatabasePaths.resolve_user_db_base_dir()
    name = DatabasePaths.CHACHA_DB_NAME
    if args.base_dir is not None and args.base_dir.expanduser().resolve() != base:
        parser.error("--base-dir must match the configured per-user database directory")

    if args.db is not None:
        paths = [args.db.expanduser().absolute()]
    else:
        paths = sorted(base.glob(f"*/{name}"))
    if not paths:
        print("No ChaChaNotes.db files found under the configured base directory")
        return

    for path in paths:
        owner = path.parent.name
        if (
            not re.fullmatch(r"[1-9][0-9]*", owner)
            or path != base / owner / name
            or path != path.resolve()
            or not path.is_file()
        ):
            parser.error("--db must be an existing configured owner's ChaChaNotes.db")
        try:
            process_db(path, owner, args.strip_inline)
        except (CharactersRAGDBError, OSError, sqlite3.Error, ValueError) as exc:
            parser.error(f"{path}: {exc}")


if __name__ == "__main__":
    main()
