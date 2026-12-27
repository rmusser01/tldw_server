#!/usr/bin/env python3
# run_migrations.py
# Description: Script to run AuthNZ database migrations
#
# Usage:
#   python run_migrations.py [--db-path PATH] [--rollback VERSION] [--status]
#

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlsplit

import asyncpg
from loguru import logger

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))


def _hub_revision_target(parser: argparse.ArgumentParser) -> tuple[str, int]:
    from tldw_Server_API.app.core.config_sections.auth import migration_dsn

    dsn = migration_dsn()
    if not dsn:
        parser.error("--mcp-hub-revisions requires TLDW_AUTHNZ_MIGRATION_DSN")
    try:
        target = urlsplit(dsn)
        port = target.port if target.port is not None else 5432
        if (
            target.scheme in {"postgres", "postgresql"}
            and target.hostname
            and "," not in target.hostname
            and target.username
            and target.path.lstrip("/")
            and 1 <= port <= 65535
        ):
            query = parse_qs(target.query, keep_blank_values=True)
            if {"host", "hostaddr", "port", "user", "database", "dbname", "service", "servicefile"} & query.keys():
                parser.error("TLDW_AUTHNZ_MIGRATION_DSN cannot supply target options in query parameters")
            return dsn, port
    except ValueError:
        pass
    parser.error("TLDW_AUTHNZ_MIGRATION_DSN must specify an explicit PostgreSQL host, user, and database")


async def _install_hub_revisions(dsn: str, port: int) -> None:
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_permission_profile_revisions_pg

    # The opt-in deployment command owns this connection; the serving pool stays guarded.
    connection = await asyncpg.connect(dsn, port=port, timeout=5.0, command_timeout=30.0)
    try:
        await ensure_mcp_permission_profile_revisions_pg(connection, hub_schema="public")
    finally:
        await connection.close(timeout=5.0)


def _resolve_sqlite_db_path(db_url: str) -> Optional[Path]:
    """Resolve a sqlite/file DATABASE_URL into a filesystem path, if applicable."""
    try:
        parsed = urlsplit(db_url)
        scheme = (parsed.scheme or "").lower().split("+", 1)[0]
    except Exception:
        scheme = ""

    if scheme not in {"sqlite", "file", ""}:
        return None

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

    _, _, fs_path = DatabasePool._resolve_sqlite_paths(db_url)
    if not fs_path or fs_path == ":memory:":
        return None

    return Path(fs_path)

def main():
    """Main function to run migrations"""
    parser = argparse.ArgumentParser(description="Run AuthNZ database migrations")
    parser.add_argument(
        "--db-path",
        type=str,
        help="Path to the database file (default: from settings)"
    )
    parser.add_argument(
        "--rollback",
        type=int,
        metavar="VERSION",
        help="Rollback to a specific migration version"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check migration status without applying changes"
    )
    parser.add_argument(
        "--target",
        type=int,
        metavar="VERSION",
        help="Migrate to a specific version (default: latest)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force migration even if database appears up to date"
    )
    parser.add_argument(
        "--mcp-hub-revisions",
        action="store_true",
        help="Install PostgreSQL Hub profile revisions with TLDW_AUTHNZ_MIGRATION_DSN",
    )

    args = parser.parse_args()

    if args.mcp_hub_revisions:
        if args.db_path is not None or args.status or args.rollback is not None or args.target is not None or args.force:
            parser.error("--mcp-hub-revisions cannot be combined with SQLite migration options")
        dsn, port = _hub_revision_target(parser)

        from tldw_Server_API.app.core.exceptions import SchemaReadinessError

        try:
            asyncio.run(_install_hub_revisions(dsn, port))
        except SchemaReadinessError:
            logger.error("MCP Hub revision migration refused: verify the public Hub relation and migration authority.")
            sys.exit(1)
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, ValueError) as exc:
            logger.error("MCP Hub revision migration failed ({})", type(exc).__name__)
            sys.exit(1)
        print("PostgreSQL MCP Hub profile revisions are installed.")
        return

    from tldw_Server_API.app.core.AuthNZ.migrations import (
        apply_authnz_migrations,
        check_migration_status,
        rollback_authnz_migrations,
    )

    # Get database path
    if args.db_path:
        db_path = Path(args.db_path)
    else:
        from tldw_Server_API.app.core.AuthNZ.database import _apply_single_user_fallback
        from tldw_Server_API.app.core.AuthNZ.settings import get_settings

        settings = get_settings()
        db_url = _apply_single_user_fallback(settings.DATABASE_URL, settings.AUTH_MODE)
        db_path = _resolve_sqlite_db_path(db_url)
        if db_path is None:
            logger.error("Only SQLite databases are supported for migrations currently")
            sys.exit(1)

    # Ensure database directory exists
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Check status
    if args.status:
        status = check_migration_status(db_path)
        print("\n=== Migration Status ===")
        print(f"Database: {db_path}")
        print(f"Current Version: {status['current_version']}")
        print(f"Latest Version: {status['latest_version']}")
        print(f"Up to Date: {'✅ Yes' if status['is_up_to_date'] else '❌ No'}")

        if status['pending_migrations']:
            print("\nPending Migrations:")
            for migration in status['pending_migrations']:
                print(f"  - Version {migration['version']}: {migration['name']}")

        sys.exit(0)

    # Rollback
    if args.rollback is not None:
        print(f"\n=== Rolling Back to Version {args.rollback} ===")
        print(f"Database: {db_path}")

        confirm = input("Are you sure you want to rollback? This may result in data loss. (yes/no): ")
        if confirm.lower() != 'yes':
            print("Rollback cancelled")
            sys.exit(0)

        try:
            rollback_authnz_migrations(db_path, args.rollback)
            print("✅ Rollback completed successfully")
        except Exception as e:
            logger.error(f"Rollback failed: {e}")
            sys.exit(1)

    # Apply migrations
    else:
        status = check_migration_status(db_path)

        if status['is_up_to_date'] and not args.force:
            print(f"\n✅ Database is already up to date (version {status['current_version']})")
            sys.exit(0)

        print("\n=== Applying Migrations ===")
        print(f"Database: {db_path}")
        print(f"Current Version: {status['current_version']}")
        print(f"Target Version: {args.target or status['latest_version']}")

        if status['pending_migrations']:
            print("\nMigrations to Apply:")
            for migration in status['pending_migrations']:
                if args.target and migration['version'] > args.target:
                    break
                print(f"  - Version {migration['version']}: {migration['name']}")

        try:
            apply_authnz_migrations(db_path, args.target)

            # Check final status
            final_status = check_migration_status(db_path)
            print("\n✅ Migrations completed successfully")
            print(f"Database is now at version {final_status['current_version']}")

        except Exception as e:
            logger.error(f"Migration failed: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
