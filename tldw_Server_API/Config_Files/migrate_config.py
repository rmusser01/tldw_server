#!/usr/bin/env python3
"""Copy provider configuration from config.txt to .env, preserving source settings."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import provider_key_migration as migration
else:
    from tldw_Server_API.Config_Files import provider_key_migration as migration


ConfigMigrator = migration.ConfigMigrator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing any files")
    parser.add_argument(
        "--no-backup", dest="backup", action="store_false", help="Skip the default config and .env backups"
    )
    parser.add_argument(
        "--config-dir", type=Path, default=Path(__file__).parent, help="Directory containing config.txt"
    )
    args = parser.parse_args()
    sys.exit(0 if ConfigMigrator(args.config_dir).migrate(dry_run=args.dry_run, backup=args.backup) else 1)


if __name__ == "__main__":
    main()
