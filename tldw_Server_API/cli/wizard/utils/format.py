from __future__ import annotations

import shutil

# Formatter commands are fixed executable paths and run with shell=False.
import subprocess  # nosec B404
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FormatResult:
    """Checked files passed all available tools. Formatted files changed on disk, even on failure."""

    checked: list[str] = field(default_factory=list)
    formatted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, list[str]] = field(default_factory=dict)
    missing_tools: list[str] = field(default_factory=list)
    would_format: list[str] = field(default_factory=list)
    error: str | None = None


def _tool_path(name: str) -> str | None:
    return shutil.which(name)


def _run_formatters(path: Path, commands: dict[str, list[str]]) -> list[str]:
    """Run each available tool and keep its diagnostics with the input file."""
    errors = []
    for tool, command in commands.items():
        try:
            proc = subprocess.run([*command, str(path)], capture_output=True, check=False)  # nosec B603
        except OSError as exc:
            errors.append(f"{tool}: {exc}")
            continue
        if proc.returncode:
            stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            stdout = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
            detail = "\n".join(part for part in (stderr, stdout) if part)
            errors.append(f"{tool} exited {proc.returncode}: {detail}".rstrip(": "))
    return errors


def maybe_format(paths: Iterable[str], *, dry_run: bool = False) -> FormatResult:
    """Run Black then Ruff on regular Python files inside the current worktree."""
    result = FormatResult()
    base = Path.cwd().resolve()
    eligible = []
    for name in paths:
        path = base / name
        if path.suffix in {".py", ".pyi"} and path.is_relative_to(base) and path.is_file() and path.resolve() == path:
            eligible.append(name)
        else:
            result.skipped.append(name)
    if not eligible:
        return result

    commands = {}
    for tool, args in (("black", []), ("ruff", ["check", "--fix"])):
        executable = _tool_path(tool)
        if executable:
            commands[tool] = [executable, *args, "--"]
        else:
            result.missing_tools.append(tool)
    if not commands:
        result.skipped.extend(eligible)
        result.error = "No formatter available. Install Black or Ruff."
        return result
    if dry_run:
        result.would_format = eligible
        return result

    for name in eligible:
        path = base / name
        errors = []
        try:
            before = path.read_bytes()
            errors = _run_formatters(path, commands)
            if path.read_bytes() != before:
                result.formatted.append(name)
        except OSError as exc:
            errors.append(str(exc))
        if errors:
            result.failed[name] = errors
        else:
            result.checked.append(name)
    return result
