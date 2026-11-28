"""Bootstrap-only evaluations configuration ledger migration and backfill."""

import sqlite3
from contextlib import closing
from pathlib import Path

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Utils.path_utils import safe_join


def provision_config_generations(conn: sqlite3.Connection) -> None:
    """Provision metadata without creating configuration or resetting tokens.

    The existing schema owner supplies the transaction. Runtime repository
    callbacks deliberately never call this function.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_rate_limit_config_generations (
            user_id TEXT PRIMARY KEY,
            reserved_generation INTEGER NOT NULL DEFAULT 0
                CHECK(typeof(reserved_generation)='integer' AND reserved_generation >= 0),
            applied_generation INTEGER NOT NULL DEFAULT 0
                CHECK(typeof(applied_generation)='integer' AND applied_generation >= 0),
            CHECK(applied_generation <= reserved_generation)
        )
    """)
    conn.execute("""
        INSERT INTO user_rate_limit_config_generations(user_id, reserved_generation, applied_generation)
        SELECT user_id, 0, 0 FROM user_rate_limits WHERE 1
        ON CONFLICT(user_id) DO NOTHING
    """)


def migrate_config_generations(db_path: str) -> None:
    """Migrate a provisioned evaluations store during its schema lifecycle."""
    uri = Path(db_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        provision_config_generations(conn)


def migrate_existing_config_generations() -> None:
    """Upgrade existing per-user stores in the startup schema-owner phase.

    Missing directories/files stay absent. Each migration opens in rw mode and
    atomically backfills the canonical ledger without rewriting stored config.
    """
    base = DatabasePaths.resolve_user_db_base_dir()
    if not base.exists():
        return
    for directory in sorted(base.iterdir()):
        if directory.is_dir():
            user_dir = DatabasePaths.resolve_user_base_directory(directory.name, base_dir_override=base)
            relative = str(Path(DatabasePaths.EVALUATIONS_SUBDIR) / DatabasePaths.EVALUATIONS_DB_NAME)
            safe_path = safe_join(str(user_dir), relative)
            if safe_path is None:
                raise ValueError("Evaluations store path is unavailable")
            path = Path(safe_path)
            if path.exists():
                migrate_config_generations(str(path))
