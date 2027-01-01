"""Inspect or reclaim the pilot audio of one owned, archived Audio Studio project."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import PurgeSummary


def _owner_id(value: str) -> int:
    if re.fullmatch(r"[1-9][0-9]{0,18}", value) is None or int(value) > 2**63 - 1:
        raise argparse.ArgumentTypeError("user ID must be a positive integer")
    return int(value)


def _project_id(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]{1,120}", value) is None:
        raise argparse.ArgumentTypeError("invalid Audio Studio project ID")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Print a JSON report for the configured installation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", required=True, type=_owner_id)
    parser.add_argument("--project-id", required=True, type=_project_id)
    parser.add_argument("--apply", action="store_true", help="Retire the pilot audio and reclaim available allocations.")
    args = parser.parse_args(argv)

    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError as AuthDatabaseError
    from tldw_Server_API.app.core.AuthNZ.exceptions import StorageError
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.exceptions import StoragePathValidationError

    try:
        report = _run_operation(args.user_id, args.project_id, args.apply)
    except KeyError:
        print("No project with that ID belongs to the selected owner.", file=sys.stderr)
        return 1
    except ValueError as error:
        message = (
            "Archive the project before inspecting or purging its pilot audio."
            if str(error) == "audio_studio_project_not_archived"
            else "The project's pilot storage records could not be resolved."
        )
        print(message, file=sys.stderr)
        return 1
    except (AuthDatabaseError, DatabaseError, StorageError, StoragePathValidationError, OSError) as error:
        print(f"Audio Studio storage operation failed ({type(error).__name__}).", file=sys.stderr)
        return 1

    print(json.dumps({
        "mode": "apply" if args.apply else "inspect",
        "user_id": args.user_id,
        "project_id": args.project_id,
        **asdict(report),
    }, sort_keys=True))
    return 2 if args.apply and report.pending_allocations else 0


def _run_operation(owner: int, project: str, apply: bool) -> PurgeSummary:
    from tldw_Server_API.app.core.config import config_without_storage_initialization

    # Maintenance uses neither a provider nor the persistent circuit breaker registry.
    key = "CIRCUIT_BREAKER_REGISTRY_MODE"
    previous_mode = os.environ.get(key)
    os.environ[key] = "memory"
    try:
        with config_without_storage_initialization():
            return asyncio.run(_operate(owner, project, apply))
    finally:
        if previous_mode is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous_mode


async def _operate(owner: int, project: str, apply: bool) -> PurgeSummary:
    from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import (
        inspect_archived_section_audio,
        purge_archived_section_audio,
    )
    operation = purge_archived_section_audio if apply else inspect_archived_section_audio
    return await operation(owner, project)


if __name__ == "__main__":
    raise SystemExit(main())
