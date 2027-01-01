#!/usr/bin/env python3
"""Copy provider credentials to .env and optionally redact verified INI sources."""

import argparse
import configparser
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if not TYPE_CHECKING and __name__ == "__main__" and not __package__:
    import provider_key_migration as migration
else:
    from tldw_Server_API.Config_Files import provider_key_migration as migration


def _build_key_mappings() -> migration.KeyMapping:
    return migration.key_mappings()


def _collect_env_vars(
    config: configparser.ConfigParser,
    api_key_mappings: migration.KeyMapping,
    existing_env: dict[str, str],
    force: bool,
) -> tuple[dict[str, str], list[migration.FoundKey]]:
    return migration.planned_updates(migration.source_values(config, api_key_mappings), existing_env, force)


def _read_env_lines(env_path: Path) -> list[str]:
    return migration.optional_text(env_path).splitlines(keepends=True)


def _write_env_file(env_path: Path, lines: list[str], env_vars: dict[str, str]) -> None:
    migration.private_write(env_path, migration.render_env("".join(lines), env_vars).encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remove-from-config", action="store_true", help="Redact verified keys after migration")
    parser.add_argument("--force", action="store_true", help="Overwrite conflicting values in .env")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing any files")
    parser.add_argument(
        "--config-dir", type=Path, default=Path(__file__).parent, help="Directory containing config.txt"
    )
    args = parser.parse_args()
    if not migration.ConfigMigrator(args.config_dir).migrate(
        general=False, dry_run=args.dry_run, force=args.force, remove=args.remove_from_config
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
