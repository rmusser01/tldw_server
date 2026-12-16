"""User and rate limit management commands for tldw Evaluations CLI."""

import asyncio
import json
import sqlite3
from collections.abc import Coroutine
from typing import TYPE_CHECKING, Any, TypeVar

import click

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance import has_evaluation_accounting
from tldw_Server_API.cli.utils.output import print_success, print_table

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

_T = TypeVar("_T")


def _run(operation: Coroutine[Any, Any, _T]) -> _T:
    try:
        return asyncio.run(operation)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        raise click.ClickException(f"Evaluation accounting failed: {exc}") from exc


def _limiter(user_id: str) -> "UserRateLimiter | None":
    path = DatabasePaths.resolve_evaluations_db_path(user_id)
    if not has_evaluation_accounting(path, user_id):
        return None
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

    # Open the verified store directly. The service factory can return a shared test limiter.
    return UserRateLimiter(db_path=str(path))


async def _list_users() -> list[dict[str, str]]:
    root = DatabasePaths.resolve_user_db_base_dir()
    try:
        owners = sorted(
            int(entry.name)
            for entry in root.iterdir()
            if entry.name.isascii() and entry.name.isdecimal() and not entry.name.startswith("0") and entry.is_dir()
        )
    except FileNotFoundError:
        return []
    users = []
    for owner in owners:
        user_id = str(owner)
        limiter = _limiter(user_id)
        if limiter is not None:
            summary = await limiter.get_usage_summary(user_id, provision=False)
            users.append({"user_id": user_id, "tier": summary["tier"]})
    return users


def _required_limiter(user_id: str) -> "UserRateLimiter":
    limiter = _limiter(user_id)
    if limiter is None:
        raise click.ClickException(f"No evaluation accounting for user {user_id}")
    return limiter


async def _summary(user_id: str) -> dict[str, Any]:
    return await _required_limiter(user_id).get_usage_summary(user_id, provision=False)


async def _set_tier(user_id: str, tier: str) -> None:
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserTier

    if not await _required_limiter(user_id).upgrade_user_tier(user_id, UserTier(tier)):
        raise click.ClickException(f"Failed to set tier for user {user_id}")


@click.group()
@click.pass_context
def users_group(ctx):
    """Manage users with existing per-user evaluation accounting records."""
    cli_context = ctx.obj["cli_context"]
    if cli_context.db_path:
        raise click.UsageError("User accounting requires per-user stores and does not support --db-path")
    cli_context.load_config()


@users_group.command("list")
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table")
def list_users(output_format):
    """List users with evaluation accounting and their current tiers."""
    users = _run(_list_users())
    if output_format == "json":
        click.echo(json.dumps(users))
    else:
        print_table(users, "Users and Tiers")


@users_group.command("limits")
@click.argument("user_id", type=click.IntRange(min=1))
@click.option("--format", "output_format", type=click.Choice(["table", "json"]), default="table")
def show_user_limits(user_id, output_format):
    """Show the user's current evaluation limits and usage."""
    summary = _run(_summary(str(user_id)))
    if output_format == "json":
        click.echo(json.dumps(summary))
    else:
        rows = [{"Metric": k.replace("_", " ").title(), "Value": v} for k, v in summary.items()]
        print_table(rows, f"User Limits: {user_id}")


@users_group.command("set-tier")
@click.argument("user_id", type=click.IntRange(min=1))
@click.argument("tier", type=click.Choice(["free", "basic", "premium", "enterprise", "custom"]))
def set_user_tier(user_id, tier):
    """Set the user's evaluation tier without changing daily usage quotas."""
    _run(_set_tier(str(user_id), tier))
    print_success(f"User {user_id} tier set to {tier}")


@users_group.command("reset")
@click.argument("user_id", type=click.IntRange(min=1))
def reset_user_limits(user_id):
    """Report that the evaluation limiter does not support manual resets."""
    raise click.ClickException(f"Reset is unsupported by the evaluation limiter for user {user_id}")
