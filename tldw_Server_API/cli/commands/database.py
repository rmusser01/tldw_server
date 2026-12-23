"""
Database management commands for tldw Evaluations CLI.
"""

import json
import sqlite3
import sys
from pathlib import Path

import click
from loguru import logger

from tldw_Server_API.cli.utils.output import print_error, print_info, print_success, print_table


@click.group()
def db_group():
    """Database management commands."""
    pass


@db_group.command('init')
@click.pass_context
def init_db(ctx):
    """Initialize database and run migrations."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()
        db_path = cli_context.config['database']['path']

        # Ensure database directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
        from tldw_Server_API.app.core.DB_Management.migrations_v6_audit_logging import migrate_audit_logging

        EvaluationsDatabase.initialize_sqlite_schema(db_path)
        if not migrate_audit_logging(db_path):
            raise RuntimeError("Evaluation audit migration failed")

        print_success(f"Database initialized at {db_path}")

    except Exception as e:
        logger.exception("Database initialization failed")
        print_error(f"Database initialization failed: {e}")
        sys.exit(1)


@db_group.command('status')
@click.option('--format', 'output_format', type=click.Choice(['table', 'json']), default='table')
@click.pass_context
def db_status(ctx, output_format):
    """Check the selected evaluation store using a read-only CLI connection."""
    from tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance import evaluation_store_status

    cli_context = ctx.obj['cli_context']
    cli_context.load_config()
    status_data = evaluation_store_status(Path(cli_context.config['database']['path']))
    if output_format == 'json':
        click.echo(json.dumps(status_data, indent=2))
    else:
        rows = [{'Metric': k.replace('_', ' ').title(), 'Value': v} for k, v in status_data.items()]
        print_table(rows, "Database Status")
    if status_data['connection_health'] != 'healthy':
        ctx.exit(1)


@db_group.command('backup')
@click.argument('backup_path', type=click.Path(path_type=Path))
@click.pass_context
def backup_db(ctx, backup_path):
    """Create database backup."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()
        db_path = Path(cli_context.config['database']['path'])

        if not db_path.exists():
            print_error(f"Database file not found: {db_path}")
            sys.exit(1)

        from tldw_Server_API.app.core.DB_Management.DB_Backups import backup_sqlite_database_file

        destination = backup_sqlite_database_file(db_path, backup_path)
        print_success(f"Database backed up to {destination}")

    except Exception as e:
        logger.exception("Database backup failed")
        print_error(f"Database backup failed: {e}")
        sys.exit(1)


@db_group.command('cleanup')
@click.option('--days', type=click.IntRange(min=1), default=90, show_default=True,
              help='Days of evaluation audit events to retain.')
@click.option('--dry-run', is_flag=True, help='Count matching events without deleting them.')
@click.pass_context
def cleanup_db(ctx, days, dry_run):
    """Remove expired evaluation audit events from the selected database."""
    from tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance import clean_evaluation_audit_events

    cli_context = ctx.obj['cli_context']
    cli_context.load_config()
    db_path = Path(cli_context.config['database']['path']).resolve()
    try:
        count = clean_evaluation_audit_events(db_path, days, dry_run=dry_run)
    except sqlite3.Error as exc:
        raise click.ClickException(f"Evaluation audit cleanup failed for {db_path}: {exc}") from exc

    action = "Would remove" if dry_run else "Removed"
    noun = "event" if count == 1 else "events"
    message = f"{action} {count} evaluation audit {noun} older than {days} days from {db_path}"
    if dry_run:
        print_info(message)
    else:
        print_success(message)
