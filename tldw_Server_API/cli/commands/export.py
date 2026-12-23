"""
Export and import commands for tldw Evaluations CLI.
"""

import csv
import json
import shutil
import sqlite3
import sys
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TextIO

import click
from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import resolve_trusted_database_path
from tldw_Server_API.app.core.DB_Management.evaluation_history import JSON_FIELDS, import_history, read_history
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.cli.utils.config import ConfigError, edit_cli_config, get_database_path, merge_config
from tldw_Server_API.cli.utils.output import print_error, print_info, print_success

_EXPORT_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ConfigError,
    csv.Error,
    json.JSONDecodeError,
    OSError,
    OverflowError,
    sqlite3.Error,
    StoragePathValidationError,
    RuntimeError,
    TypeError,
    ValueError,
)


@click.group()
def export_group():
    """Export and import functionality."""
    pass


def _history_path(config: dict[str, Any]) -> Path:
    """Resolve the configured store without falling back after an invalid selection."""
    return resolve_trusted_database_path(get_database_path(config), label="evaluations_db_path")


def _write_history(handle: TextIO, output_format: str, fields: tuple[str, ...], records: Iterable[dict]) -> int:
    """Write a valid empty or populated export without collecting its records."""
    count = 0
    if output_format == "csv":
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({**record, **{k: json.dumps(record[k], ensure_ascii=False, allow_nan=False) for k in JSON_FIELDS}})
            count += 1
    else:
        handle.write("[")
        for record in records:
            handle.write(",\n" if count else "\n")
            json.dump(record, handle, ensure_ascii=False, allow_nan=False)
            count += 1
        handle.write("\n]\n" if count else "]\n")
    return count


@export_group.command('evaluations')
@click.argument('output_file', type=click.Path(path_type=Path))
@click.option('--format', 'output_format', type=click.Choice(['json', 'csv']), default='json', help='Export format')
@click.option('--limit', type=click.IntRange(min=0), help='Maximum number of records (default: all)')
@click.option('--days', type=click.IntRange(min=0), help='Export records within the last N days, in UTC')
@click.pass_context
def export_evaluations(ctx, output_file, output_format, limit, days):
    """Export evaluation history from the selected database."""
    cli_context = ctx.obj['cli_context']
    try:
        cli_context.load_config()
        db_path = _history_path(cli_context.config)
        destination = output_file.resolve()
        for suffix in ("", "-journal", "-wal", "-shm"):
            protected = Path(str(db_path) + suffix)
            if destination == protected or (destination.exists() and protected.exists() and destination.samefile(protected)):
                raise ValueError("output path overlaps the selected database")
        window = None
        if days is not None:
            now = datetime.now(timezone.utc)
            start = now - timedelta(days=days) if days < now.toordinal() else datetime.min.replace(tzinfo=timezone.utc)
            window = start, now
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as directory:
            staged = Path(directory) / "history"
            staged.touch(mode=0o600)
            with read_history(db_path, limit=limit, window=window) as (fields, records):
                with staged.open("w", encoding="utf-8", newline="") as handle:
                    count = _write_history(handle, output_format, fields, records)
            if destination.exists():
                shutil.copymode(destination, staged)
            staged.replace(destination)
        print_success(f"Exported {count} evaluations to {output_file}")
    except _EXPORT_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Evaluation export failed: {}", e)
        print_error(f"Evaluation export failed: {e}")
        sys.exit(1)


@export_group.command('config')
@click.argument('output_file', type=click.Path(path_type=Path))
@click.pass_context
def export_config(ctx, output_file):
    """Export current configuration."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()

        # Ensure output directory exists
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Export configuration
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(cli_context.config, f, indent=2, default=str)

        print_success(f"Configuration exported to {output_file}")

    except _EXPORT_NONCRITICAL_EXCEPTIONS as e:
        logger.exception("Configuration export failed")
        print_error(f"Configuration export failed: {e}")
        sys.exit(1)


@export_group.command('metrics')
@click.argument('output_file', type=click.Path(path_type=Path))
@click.pass_context
def export_metrics(ctx, output_file):
    """Export current metrics data."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()

        from tldw_Server_API.app.core.Evaluations.metrics import get_metrics

        metrics = get_metrics()

        if metrics.enabled:
            metrics_data = metrics.get_metrics()

            # Ensure output directory exists
            output_file.parent.mkdir(parents=True, exist_ok=True)

            # Write metrics data
            with open(output_file, 'wb') as f:
                f.write(metrics_data)

            print_success(f"Metrics exported to {output_file}")
        else:
            print_error("Metrics collection is not enabled")
            sys.exit(1)

    except _EXPORT_NONCRITICAL_EXCEPTIONS as e:
        logger.exception("Metrics export failed")
        print_error(f"Metrics export failed: {e}")
        sys.exit(1)


@export_group.command('import')
@click.argument('input_file', type=click.Path(exists=True, readable=True, path_type=Path))
@click.option('--type', 'import_type', type=click.Choice(['evaluations', 'config']), required=True, help='Type of data to import')
@click.option('--dry-run', is_flag=True, help='Show what would be imported without importing')
@click.pass_context
def import_data(ctx, input_file, import_type, dry_run):
    """Import evaluation data or merge settings into the selected evaluation YAML file."""
    cli_context = ctx.obj['cli_context']

    try:
        if import_type == "evaluations":
            cli_context.load_config()

        with input_file.open(encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON batch: {exc}") from exc

        if import_type == 'evaluations':
            records = data if isinstance(data, list) else [data]
            count, skipped = import_history(_history_path(cli_context.config), records, dry_run=dry_run)
            if dry_run:
                print_info(f"DRY RUN: Would import {count} evaluations ({skipped} already present)")
            else:
                print_success(f"Imported {count} evaluations ({skipped} already present)")
        elif import_type == 'config':
            if not isinstance(data, dict):
                raise ConfigError("A configuration import must contain a JSON object")
            if dry_run:
                print_info(f"DRY RUN: Would import 1 {import_type} record(s)")
                return
            with edit_cli_config(cli_context.config_path) as document:
                document.update(merge_config(document, data))

            print_success("Configuration imported and saved")

    except _EXPORT_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Data import failed: {}", e)
        print_error(f"Data import failed: {e}")
        sys.exit(1)
