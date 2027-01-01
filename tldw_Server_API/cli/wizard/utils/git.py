from __future__ import annotations

import os
import shutil

# Git command is fixed and runs with shell=False.
import subprocess  # nosec B404
from pathlib import Path


def is_git_repo(base: Path) -> bool:
    return (base / ".git").exists()


def changed_or_untracked_files(base: Path) -> list[str]:
    """List changed destinations relative to a Git root. Propagate discovery failures."""
    if not is_git_repo(base):
        return []
    git = shutil.which("git")
    if not git:
        raise FileNotFoundError("Git executable not found")
    output = subprocess.check_output(  # nosec B603
        [git, "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=base,
        stderr=subprocess.PIPE,
    )
    records = iter(output.split(b"\0"))
    files = []
    for record in records:
        if not record:
            continue
        status = record[:2]
        if b"R" in status or b"C" in status:
            # With -z the destination comes first, followed by the original pathname.
            next(records)
        if b"D" not in status:
            files.append(os.fsdecode(record[3:]))
    return files
