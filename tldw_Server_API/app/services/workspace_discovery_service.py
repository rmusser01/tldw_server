"""Workspace discovery service.

Scans a directory tree to find candidate workspaces (git repos,
Node.js/Python/Rust/Go projects) and extracts git metadata.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

# All discovery and health requests on a worker share this child budget.
_GIT_CHILD_LIMIT = 8
_GIT_TIMEOUT_SECONDS = 10
_GIT_OUTPUT_LIMIT = 64 * 1024
_git_slots: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakValueDictionary()

from tldw_Server_API.app.core.Agent_Orchestration.git_remote import public_git_remote

# Markers that identify a project root
DEFAULT_MARKERS: list[str] = [
    ".git",
    "package.json",
    "pyproject.toml",
    "Cargo.toml",
    "go.mod",
]


@dataclass
class DiscoveredWorkspace:
    """A candidate workspace found by directory scanning."""

    root_path: str
    name: str
    workspace_type: str = "discovered"
    git_remote_url: str | None = None
    git_default_branch: str | None = None
    git_current_branch: str | None = None
    git_is_dirty: bool | None = None
    markers: list[str] = field(default_factory=list)
    already_registered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_path": self.root_path,
            "name": self.name,
            "workspace_type": self.workspace_type,
            "git_remote_url": self.git_remote_url,
            "git_default_branch": self.git_default_branch,
            "git_current_branch": self.git_current_branch,
            "git_is_dirty": self.git_is_dirty,
            "markers": list(self.markers),
            "already_registered": self.already_registered,
        }


async def _read_git_output(stream: asyncio.StreamReader, *, status: bool) -> str | None:
    """Drain the pipe, retaining only a dirty marker or bounded metadata."""
    output = bytearray()
    while chunk := await stream.read(_GIT_OUTPUT_LIMIT):
        if status:
            output = bytearray(b"1")
        elif len(output) <= _GIT_OUTPUT_LIMIT:
            output.extend(chunk)
    if len(output) > _GIT_OUTPUT_LIMIT:
        return None
    return output.decode(errors="replace").strip()


async def _run_git_command(cwd: str, *args: str) -> str | None:
    """Return metadata or a status marker, reserving a slot until the child exits."""
    slots = _git_slots.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(_GIT_CHILD_LIMIT))
    async with slots:
        try:
            proc = await asyncio.create_subprocess_exec(
                "git",
                *args,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            waiter = asyncio.create_task(proc.wait())
            try:
                async with asyncio.timeout(_GIT_TIMEOUT_SECONDS):
                    if proc.stdout is None:
                        raise OSError("Git stdout unavailable")
                    output = await _read_git_output(proc.stdout, status=args[0] == "status")
                    return output if await asyncio.shield(waiter) == 0 else None
            except BaseException:
                # A paused stdout pipe can prevent wait() from completing after kill.
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                if proc.stdout is not None:
                    with suppress(OSError):
                        await _read_git_output(proc.stdout, status=True)
                await waiter
                raise
        except OSError:
            return None


async def _extract_git_metadata(
    repo_path: str,
) -> dict[str, Any]:
    """Extract git metadata from a repository directory."""
    result: dict[str, Any] = {
        "git_remote_url": None,
        "git_default_branch": None,
        "git_current_branch": None,
        "git_is_dirty": None,
    }

    remote_url, current_branch, default_branch, porcelain = await asyncio.gather(
        _run_git_command(repo_path, "remote", "get-url", "origin"),
        _run_git_command(repo_path, "rev-parse", "--abbrev-ref", "HEAD"),
        _run_git_command(repo_path, "symbolic-ref", "refs/remotes/origin/HEAD", "--short"),
        _run_git_command(repo_path, "status", "--porcelain"),
        return_exceptions=True,
    )

    if isinstance(remote_url, str):
        result["git_remote_url"] = public_git_remote(remote_url)
    if isinstance(current_branch, str):
        result["git_current_branch"] = current_branch
    if isinstance(default_branch, str):
        # e.g. "origin/main" → "main"
        result["git_default_branch"] = default_branch.split("/", 1)[-1] if "/" in default_branch else default_branch
    if isinstance(porcelain, str):
        result["git_is_dirty"] = len(porcelain) > 0

    return result


class WorkspaceDiscoveryService:
    """Discovers candidate workspaces by scanning directory trees."""

    async def discover(
        self,
        base_path: str,
        max_depth: int = 3,
        patterns: list[str] | None = None,
        registered_paths: set[str] | None = None,
    ) -> list[DiscoveredWorkspace]:
        """Walk directory tree, identify project roots, extract git metadata.

        Args:
            base_path: Absolute path to start scanning from.
            max_depth: Maximum directory depth to traverse.
            patterns: Marker files/dirs to look for. Defaults to DEFAULT_MARKERS.
            registered_paths: Set of already-registered root_paths for
                ``already_registered`` tagging.

        Returns:
            List of discovered workspace candidates.
        """
        markers = set(patterns or DEFAULT_MARKERS)
        registered = registered_paths or set()
        base = Path(base_path).resolve()

        if not base.is_dir():
            return []

        # Collect candidates synchronously (filesystem I/O is fast for listing)
        candidates = await asyncio.to_thread(
            self._scan_tree,
            base,
            markers,
            max_depth,
        )

        # Bound pending work as well as active children for large directory trees.
        results: list[DiscoveredWorkspace] = []
        for batch in batched(candidates, _GIT_CHILD_LIMIT):
            git_results = await asyncio.gather(
                *(_extract_git_metadata(str(path)) if ".git" in found else _noop_git() for path, found in batch)
            )
            for (path, found_markers), git_meta in zip(batch, git_results):
                path_str = str(path)
                results.append(
                    DiscoveredWorkspace(
                        root_path=path_str,
                        name=path.name,
                        markers=sorted(found_markers),
                        already_registered=path_str in registered,
                        **git_meta,
                    )
                )

        results.sort(key=lambda w: w.root_path)
        return results

    @staticmethod
    def _scan_tree(
        base: Path,
        markers: set[str],
        max_depth: int,
    ) -> list[tuple[Path, list[str]]]:
        """Walk a directory tree up to max_depth, collecting marker hits.

        Uses followlinks=False to avoid symlink loops.
        When a directory is identified as a project root (has markers),
        its subtree is still scanned for nested projects (monorepo support).
        """
        candidates: list[tuple[Path, list[str]]] = []

        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            current = Path(dirpath)
            depth = len(current.relative_to(base).parts)
            if depth > max_depth:
                dirnames.clear()
                continue

            # Skip hidden directories (except .git which is a marker)
            dirnames[:] = [d for d in dirnames if not d.startswith(".") or d in markers]

            # Check for markers
            all_entries = set(dirnames) | set(filenames)
            found = sorted(markers & all_entries)
            if found:
                candidates.append((current, found))

        return candidates


async def _noop_git() -> dict[str, Any]:
    """Return empty git metadata for non-git directories."""
    return {
        "git_remote_url": None,
        "git_default_branch": None,
        "git_current_branch": None,
        "git_is_dirty": None,
    }
