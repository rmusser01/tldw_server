"""Create, restore, and maintain sandbox workspace snapshots."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.Utils.path_utils import safe_join

_SNAPSHOTS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    EOFError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    shutil.Error,
    tarfile.TarError,
)

_SAFE_SNAPSHOT_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_HASHED_SESSION_DIR = re.compile(r"session_id_[0-9a-f]{32}")
_HASHED_SNAPSHOT_STEM = re.compile(r"snapshot_id_[0-9a-f]{32}")


class SnapshotManager:
    """Manages session snapshots for checkpoint/restore workflows.

    Provides the ability to create snapshots of session workspaces,
    restore from snapshots, and clone sessions with their current state.
    """

    def __init__(self, storage_path: str | None = None) -> None:
        """Initialize the snapshot manager.

        Args:
            storage_path: Base path for storing snapshots. Defaults to
                         SANDBOX_SNAPSHOT_PATH env var or /tmp/sandbox_snapshots.
        """
        if storage_path:
            self.storage_path = Path(storage_path).resolve(strict=False)
        else:
            self.storage_path = Path(
                os.getenv(
                    "SANDBOX_SNAPSHOT_PATH",
                    os.path.join(os.path.dirname(__file__), "..", "..", "..", "tmp_dir", "sandbox_snapshots")
                )
            ).resolve(strict=False)
        # Ensure storage directory exists
        try:
            os.makedirs(self.storage_path, exist_ok=True)
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Failed to create snapshot storage path: {e}")

    @staticmethod
    def _raw_storage_component(value: str, *, label: str) -> str:
        """Return a validated legacy snapshot storage path component."""
        component = str(value or "").strip()
        if not component or "/" in component or "\\" in component:
            raise ValueError(f"Invalid {label}")
        if not _SAFE_SNAPSHOT_COMPONENT_RE.fullmatch(component):
            raise ValueError(f"Invalid {label}")
        return component

    @classmethod
    def _safe_storage_component(cls, value: str, *, label: str) -> str:
        """Return a filesystem-safe snapshot storage path component."""
        component = cls._raw_storage_component(value, label=label)
        return f"{label}_{hashlib.sha256(component.encode('utf-8')).hexdigest()[:32]}"

    def _snapshot_dir(self, session_id: str) -> Path:
        """Get the directory for a session's snapshots."""
        safe_session_id = self._safe_storage_component(session_id, label="session_id")
        base = Path(self.storage_path).resolve(strict=False)
        return Path(safe_join(
            str(base),
            safe_session_id,
            error_factory=lambda _exc: ValueError("Invalid session_id"),
        ))

    def _legacy_snapshot_dir(self, session_id: str) -> Path:
        """Get the legacy raw-id directory for a session's snapshots."""
        raw_session_id = self._raw_storage_component(session_id, label="session_id")
        base = Path(self.storage_path).resolve(strict=False)
        return Path(safe_join(
            str(base),
            raw_session_id,
            error_factory=lambda _exc: ValueError("Invalid session_id"),
        ))

    def _snapshot_dirs(self, session_id: str) -> list[Path]:
        """Return current and legacy snapshot directories for lookup."""
        current = self._snapshot_dir(session_id)
        legacy = self._legacy_snapshot_dir(session_id)
        return [current] if current == legacy else [current, legacy]

    @staticmethod
    def _storage_file(directory: Path, filename: str) -> Path:
        """Reject links and escapes before accessing a snapshot storage file."""
        return Path(safe_join(
            str(directory),
            filename,
            error_factory=lambda _exc: ValueError("Invalid snapshot storage path"),
        ))

    def _snapshot_path(self, session_id: str, snapshot_id: str) -> Path:
        """Get the full path for a specific snapshot archive."""
        safe_snapshot_id = self._safe_storage_component(snapshot_id, label="snapshot_id")
        return self._storage_file(self._snapshot_dir(session_id), f"{safe_snapshot_id}.tar.gz")

    def _legacy_snapshot_path(self, session_id: str, snapshot_id: str) -> Path:
        """Get the legacy raw-id path for a specific snapshot archive."""
        raw_snapshot_id = self._raw_storage_component(snapshot_id, label="snapshot_id")
        return self._storage_file(self._legacy_snapshot_dir(session_id), f"{raw_snapshot_id}.tar.gz")

    def _existing_snapshot_path(self, session_id: str, snapshot_id: str) -> Path:
        """Return the existing current or legacy archive path, preferring current."""
        current = self._snapshot_path(session_id, snapshot_id)
        if current.exists():
            return current
        return self._legacy_snapshot_path(session_id, snapshot_id)

    @staticmethod
    def _has_symlink_ancestor(path: Path) -> bool:
        """Return True when any existing parent component is a symlink."""
        absolute = Path(os.path.abspath(path))
        return any(parent.is_symlink() for parent in reversed(absolute.parents))

    @classmethod
    def _resolve_workspace_root(cls, workspace_path: str, *, require_existing_dir: bool) -> Path:
        """Resolve and validate a sandbox workspace root path."""
        raw_path = str(workspace_path or "").strip()
        if not raw_path:
            raise ValueError("Invalid workspace path")
        raw_root = Path(raw_path)
        if raw_root.is_symlink():
            raise ValueError("Refusing symlink workspace root")
        if cls._has_symlink_ancestor(raw_root):
            raise ValueError("Refusing symlink workspace ancestor")
        root = raw_root.resolve(strict=False)
        if require_existing_dir and not root.is_dir():
            raise ValueError(f"Invalid workspace path: {workspace_path}")
        if root.exists() and not root.is_dir():
            raise ValueError(f"Invalid workspace path: {workspace_path}")
        return root

    def _metadata_path(self, session_id: str, snapshot_id: str) -> Path:
        """Get the path for a snapshot's metadata file."""
        safe_snapshot_id = self._safe_storage_component(snapshot_id, label="snapshot_id")
        return self._storage_file(self._snapshot_dir(session_id), f"{safe_snapshot_id}.meta.json")

    def _legacy_metadata_path(self, session_id: str, snapshot_id: str) -> Path:
        """Get the legacy raw-id path for a snapshot's metadata file."""
        raw_snapshot_id = self._raw_storage_component(snapshot_id, label="snapshot_id")
        return self._storage_file(self._legacy_snapshot_dir(session_id), f"{raw_snapshot_id}.meta.json")

    @staticmethod
    def _validate_tar_member(member: tarfile.TarInfo, extract_root: Path) -> None:
        """Validate a tar archive member before extraction."""
        if member.islnk() or member.issym():
            raise ValueError(f"Refusing to extract link member: {member.name}")
        if member.ischr() or member.isblk() or member.isfifo():
            raise ValueError(f"Refusing to extract special device member: {member.name}")
        if not (member.isdir() or member.isreg()):
            raise ValueError(f"Unsupported tar member type: {member.name}")

        target = (extract_root / member.name).resolve()
        root = extract_root.resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"Path traversal detected: {member.name}")

    @staticmethod
    def _validate_workspace_tree_for_copy(workspace_root: Path) -> None:
        """Validate workspace tree for snapshot/clone copy semantics.

        Policy: reject symlinks and any path resolution outside workspace root.
        """
        if workspace_root.is_symlink():
            raise ValueError("Refusing symlink workspace root")
        root = workspace_root.resolve()
        for current, dirnames, filenames in os.walk(workspace_root, topdown=True, followlinks=False):
            cur_path = Path(current)
            cur_resolved = cur_path.resolve()
            if cur_resolved != root and root not in cur_resolved.parents:
                raise ValueError(f"Workspace path traversal detected: {cur_path}")
            for name in [*dirnames, *filenames]:
                entry = cur_path / name
                if entry.is_symlink():
                    rel = entry.relative_to(workspace_root)
                    raise ValueError(f"Refusing symlink workspace entry: {rel}")

    @staticmethod
    def _is_atomic_temp_entry(path: Path) -> bool:
        """Return True for common atomic-write scratch entries."""
        return path.name.endswith(".tmp")

    def _add_workspace_item_to_tar(self, tar: tarfile.TarFile, item_path: Path, arcname: str) -> None:
        """Add a workspace entry, tolerating transient atomic-write races."""
        for attempt in range(4):
            try:
                tar.add(str(item_path), arcname=arcname)
                return
            except FileNotFoundError:
                # Concurrent atomic writers can remove temporary files between
                # directory enumeration and archive insertion.
                return
            except PermissionError:
                if self._is_atomic_temp_entry(item_path):
                    # Windows may expose a scratch file while the writer still
                    # holds an exclusive handle; scratch entries are non-state.
                    return
                if attempt == 3:
                    raise
                time.sleep(0.01 * (attempt + 1))

    def create_snapshot(self, session_id: str, workspace_path: str) -> dict:
        """Create a snapshot of the session workspace.

        Creates a compressed tarball of the workspace directory and stores
        metadata about the snapshot.

        Args:
            session_id: The session ID to associate the snapshot with.
            workspace_path: The path to the workspace directory to snapshot.

        Returns:
            A dictionary containing snapshot_id, created_at, and size_bytes.

        Raises:
            ValueError: If the workspace path doesn't exist or isn't a directory.
            IOError: If the archive or its metadata could not be published.
        """
        workspace_root = self._resolve_workspace_root(workspace_path, require_existing_dir=True)
        self._validate_workspace_tree_for_copy(workspace_root)

        snapshot_id = f"snap-{uuid.uuid4().hex[:12]}"
        snapshot_dir = self._snapshot_dir(session_id)
        snapshot_path = self._snapshot_path(session_id, snapshot_id)
        metadata_path = self._metadata_path(session_id, snapshot_id)

        try:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
            raise OSError(f"Failed to create snapshot directory: {e}") from e

        try:
            with tempfile.TemporaryDirectory(dir=snapshot_dir, prefix=".pending-") as staging:
                staged_archive = Path(staging) / snapshot_path.name
                staged_metadata = Path(staging) / metadata_path.name
                with tarfile.open(staged_archive, "w:gz") as tar:
                    for item_path in workspace_root.iterdir():
                        self._add_workspace_item_to_tar(tar, item_path, item_path.name)

                result = {
                    "snapshot_id": snapshot_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "size_bytes": staged_archive.stat().st_size,
                }
                metadata = {**result, "session_id": session_id, "workspace_path": str(workspace_root)}
                with staged_metadata.open("w", encoding="utf-8") as stream:
                    json.dump(metadata, stream, indent=2)

                # Commit the archive last. Readers and collectors only consider final archives.
                if metadata_path.exists() or snapshot_path.exists():
                    raise FileExistsError("Snapshot already exists")
                os.replace(staged_metadata, metadata_path)
                try:
                    os.replace(staged_archive, snapshot_path)
                except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS:
                    metadata_path.unlink(missing_ok=True)
                    raise
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
            raise OSError(f"Failed to create snapshot: {exc}") from exc
        return result

    def restore_snapshot(
        self, session_id: str, snapshot_id: str, workspace_path: str
    ) -> bool:
        """Restore session workspace from a snapshot.

        Clears the current workspace and extracts the snapshot archive.

        Args:
            session_id: The session ID owning the snapshot.
            snapshot_id: The snapshot ID to restore.
            workspace_path: The path to restore the workspace to.

        Returns:
            True if restoration was successful.

        Raises:
            ValueError: If the snapshot or workspace path is invalid.
            IOError: If there's an error extracting the snapshot.
        """
        snapshot_path = self._existing_snapshot_path(session_id, snapshot_id)

        if not snapshot_path.exists():
            raise ValueError(f"Snapshot not found: {snapshot_id}")

        workspace_root = self._resolve_workspace_root(workspace_path, require_existing_dir=False)
        if workspace_root.exists():
            if not workspace_root.is_dir():
                raise ValueError(f"Invalid workspace path: {workspace_path}")
            self._validate_workspace_tree_for_copy(workspace_root)
        backup_path = workspace_root.parent / f".restore_backup_{uuid.uuid4().hex}"

        # Take a backup first so failed restore can roll back atomically.
        try:
            if workspace_root.exists() and workspace_root.is_dir():
                shutil.copytree(str(workspace_root), str(backup_path), dirs_exist_ok=False)
            else:
                workspace_root.mkdir(parents=True, exist_ok=True)
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
            raise OSError(f"Failed to backup workspace before restore: {e}") from e

        # Clear current workspace (but keep the directory)
        try:
            if workspace_root.is_dir():
                for item_path in workspace_root.iterdir():
                    if item_path.is_dir():
                        shutil.rmtree(item_path, ignore_errors=True)
                    else:
                        with contextlib.suppress(_SNAPSHOTS_NONCRITICAL_EXCEPTIONS):
                            item_path.unlink()
            else:
                workspace_root.mkdir(parents=True, exist_ok=True)
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
            with contextlib.suppress(_SNAPSHOTS_NONCRITICAL_EXCEPTIONS):
                if backup_path.exists():
                    if workspace_root.is_dir():
                        shutil.rmtree(workspace_root, ignore_errors=True)
                    workspace_root.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(str(backup_path), str(workspace_root), dirs_exist_ok=True)
                    shutil.rmtree(backup_path, ignore_errors=True)
            raise OSError(f"Failed to clear workspace: {e}") from e

        # Extract snapshot
        try:
            with tarfile.open(snapshot_path, "r:gz") as tar:
                for member in tar.getmembers():
                    self._validate_tar_member(member, workspace_root)
                    tar.extract(member, str(workspace_root))
        except ValueError:
            with contextlib.suppress(_SNAPSHOTS_NONCRITICAL_EXCEPTIONS):
                if backup_path.exists():
                    if workspace_root.is_dir():
                        shutil.rmtree(workspace_root, ignore_errors=True)
                    workspace_root.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(str(backup_path), str(workspace_root), dirs_exist_ok=True)
                    shutil.rmtree(backup_path, ignore_errors=True)
            raise
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
            with contextlib.suppress(_SNAPSHOTS_NONCRITICAL_EXCEPTIONS):
                if backup_path.exists():
                    if workspace_root.is_dir():
                        shutil.rmtree(workspace_root, ignore_errors=True)
                    workspace_root.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(str(backup_path), str(workspace_root), dirs_exist_ok=True)
                    shutil.rmtree(backup_path, ignore_errors=True)
            raise OSError(f"Failed to extract snapshot: {e}") from e
        finally:
            with contextlib.suppress(_SNAPSHOTS_NONCRITICAL_EXCEPTIONS):
                shutil.rmtree(backup_path, ignore_errors=True)

        return True

    def clone_session(
        self,
        source_session_id: str,
        source_workspace: str,
        new_session_id: str,
        new_workspace: str,
    ) -> bool:
        """Clone a session by copying its workspace.

        Creates a copy of the source workspace in the new location.

        Args:
            source_session_id: The source session ID (for logging/tracking).
            source_workspace: The path to the source workspace.
            new_session_id: The new session ID (for logging/tracking).
            new_workspace: The path for the new workspace.

        Returns:
            True if cloning was successful.

        Raises:
            ValueError: If paths are invalid.
            IOError: If there's an error copying the workspace.
        """
        source_root = self._resolve_workspace_root(source_workspace, require_existing_dir=True)
        new_root = self._resolve_workspace_root(new_workspace, require_existing_dir=False)

        self._validate_workspace_tree_for_copy(source_root)

        try:
            # Ensure parent directory exists
            new_root.parent.mkdir(parents=True, exist_ok=True)

            # Copy the workspace
            if new_root.exists():
                shutil.rmtree(new_root, ignore_errors=True)

            shutil.copytree(str(source_root), str(new_root), dirs_exist_ok=True)
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
            raise OSError(f"Failed to clone workspace: {e}") from e

        logger.info(f"Cloned session {source_session_id} to {new_session_id}")
        return True

    def list_snapshots(self, session_id: str) -> list[dict]:
        """List all snapshots for a session.

        Args:
            session_id: The session ID to list snapshots for.

        Returns:
            A list of snapshot metadata dictionaries, sorted by created_at (newest first).
        """
        snapshots: list[dict] = []
        seen: set[str] = set()

        for directory in self._snapshot_dirs(session_id):
            for metadata, _, _ in self._quota_entries_for_directory(directory):
                snapshot_id = metadata.get("snapshot_id")
                if snapshot_id and snapshot_id not in seen and metadata.get("session_id", session_id) == session_id:
                    snapshots.append(metadata)
                    seen.add(snapshot_id)

        # Sort by created_at, newest first
        snapshots.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return snapshots

    def delete_snapshot(self, session_id: str, snapshot_id: str) -> bool:
        """Delete a specific snapshot.

        Args:
            session_id: The session ID owning the snapshot.
            snapshot_id: The snapshot ID to delete.

        Returns:
            True if deletion was successful or snapshot didn't exist.
        """
        deleted = False
        archive_deletion_failed = False
        path_pairs = {
            (
                self._snapshot_path(session_id, snapshot_id),
                self._metadata_path(session_id, snapshot_id),
            ),
            (
                self._legacy_snapshot_path(session_id, snapshot_id),
                self._legacy_metadata_path(session_id, snapshot_id),
            ),
        }

        for snapshot_path, metadata_path in path_pairs:
            try:
                if snapshot_path.exists():
                    snapshot_path.unlink()
                    deleted = True
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Failed to delete snapshot archive {snapshot_id}: {e}")
                archive_deletion_failed = True
                continue
            try:
                if metadata_path.exists():
                    metadata_path.unlink()
                    deleted = True
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Failed to delete snapshot metadata {snapshot_id}: {e}")

        if archive_deletion_failed:
            return False

        # Clean up empty session snapshot directory
        try:
            for snapshot_dir in self._snapshot_dirs(session_id):
                if snapshot_dir.exists() and not any(snapshot_dir.iterdir()):
                    snapshot_dir.rmdir()
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS:
            pass

        return deleted

    def cleanup_session_snapshots(self, session_id: str) -> int:
        """Delete all snapshots for a session.

        Args:
            session_id: The session ID to clean up.

        Returns:
            The number of snapshots deleted.
        """
        count = 0
        for snapshot_dir in self._snapshot_dirs(session_id):
            if not snapshot_dir.exists():
                continue
            try:
                # Count archives before deletion
                count += len(list(snapshot_dir.glob("*.tar.gz")))
                # Remove the entire directory
                shutil.rmtree(snapshot_dir, ignore_errors=True)
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Failed to cleanup session snapshots: {e}")

        return count

    def get_snapshot_info(self, session_id: str, snapshot_id: str) -> dict | None:
        """Get information about a specific snapshot.

        Args:
            session_id: The session ID owning the snapshot.
            snapshot_id: The snapshot ID to get info for.

        Returns:
            Snapshot metadata dictionary or None if not found.
        """
        for directory in self._snapshot_dirs(session_id):
            try:
                stem = self._snapshot_stem(directory, snapshot_id)
                archive = self._storage_file(directory, f"{stem}.tar.gz")
                sidecar = self._storage_file(directory, f"{stem}.meta.json")
                if archive.is_file():
                    metadata = self._read_metadata(sidecar)
                    if metadata.get("snapshot_id") == snapshot_id and metadata.get("session_id", session_id) == session_id:
                        metadata["size_bytes"] = archive.stat().st_size
                        return metadata
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Unavailable snapshot info for {} in {}: {}", snapshot_id, directory, exc)
                continue
        return None

    def get_total_size(self, session_id: str) -> int:
        """Get the total size of all snapshots for a session.

        Args:
            session_id: The session ID to calculate size for.

        Returns:
            Total size in bytes.
        """
        return sum(
            metadata["size_bytes"]
            for directory in self._snapshot_dirs(session_id)
            for metadata, _, _ in self._quota_entries_for_directory(directory)
        )

    def enforce_quota(
        self, session_id: str, max_snapshots: int = 10, max_size_mb: int = 256
    ) -> list[str]:
        """Charge all archives to quota and return only evicted public snapshot IDs."""
        deleted = self._enforce_quota_for_directories(
            self._snapshot_dirs(session_id), max_snapshots=max_snapshots, max_size_mb=max_size_mb
        )
        return [snapshot_id for snapshot_id in deleted if snapshot_id]

    @classmethod
    def _snapshot_stem(cls, directory: Path, snapshot_id: str) -> str:
        """Map a public ID to its archive stem in the current or legacy layout."""
        if _HASHED_SESSION_DIR.fullmatch(directory.name):
            return cls._safe_storage_component(snapshot_id, label="snapshot_id")
        return cls._raw_storage_component(snapshot_id, label="snapshot_id")

    @classmethod
    def _read_metadata(cls, sidecar: Path) -> dict:
        """Return only metadata belonging to this physical pair, or an empty orphan record."""
        try:
            with sidecar.open(encoding="utf-8") as stream:
                metadata = json.load(stream)
            if not isinstance(metadata["snapshot_id"], str):
                return {}
            stem = cls._snapshot_stem(sidecar.parent, metadata["snapshot_id"])
            if sidecar.name == f"{stem}.meta.json" and isinstance(metadata.get("created_at", ""), str):
                return metadata
        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Unavailable snapshot metadata {}: {}", sidecar, exc)
        return {}

    @classmethod
    def _quota_entries_for_directory(cls, snapshot_dir: Path) -> list[tuple[dict, Path, Path]]:
        """Count final archives even without readable metadata. Never mutate them on read."""
        entries: list[tuple[dict, Path, Path]] = []
        for archive in snapshot_dir.glob("*.tar.gz"):
            try:
                archive = cls._storage_file(snapshot_dir, archive.name)
                if not archive.is_file():
                    continue
                stem = archive.name.removesuffix(".tar.gz")
                sidecar = cls._storage_file(snapshot_dir, f"{stem}.meta.json")
                metadata = cls._read_metadata(sidecar)
                if not metadata:
                    # Unpaired files need a recognizable storage name before quota can evict them.
                    if _HASHED_SESSION_DIR.fullmatch(snapshot_dir.name):
                        if not _HASHED_SNAPSHOT_STEM.fullmatch(stem):
                            continue
                    elif not stem.startswith("snap-") or not _SAFE_SNAPSHOT_COMPONENT_RE.fullmatch(stem):
                        continue
                metadata["size_bytes"] = archive.stat().st_size
                entries.append((metadata, archive, sidecar))
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Unavailable snapshot archive {}: {}", archive, exc)
        return entries

    def _enforce_quota_for_directory(
        self,
        snapshot_dir: Path,
        *,
        max_snapshots: int,
        max_size_mb: int,
    ) -> list[str]:
        """Enforce quotas without re-hashing a discovered session directory name."""
        deleted = self._enforce_quota_for_directories(
            [snapshot_dir], max_snapshots=max_snapshots, max_size_mb=max_size_mb
        )
        return [snapshot_id for snapshot_id in deleted if snapshot_id]

    def _enforce_quota_for_directories(
        self,
        snapshot_dirs: list[Path],
        *,
        max_snapshots: int,
        max_size_mb: int,
        evict_orphans_only: bool = False,
        remove_empty_dirs: bool = True,
    ) -> list[str | None]:
        """Evict unlisted archives first, then oldest pairs. An orphan has no public ID."""
        entries = [
            entry
            for snapshot_dir in snapshot_dirs
            for entry in self._quota_entries_for_directory(snapshot_dir)
        ]
        entries.sort(key=lambda entry: (bool(entry[0].get("snapshot_id")), entry[0].get("created_at", "")))
        deleted: list[str | None] = []
        total_size = sum(entry[0]["size_bytes"] for entry in entries)
        for metadata, archive_path, metadata_path in entries:
            if len(entries) - len(deleted) <= max_snapshots and total_size <= max_size_mb * 1024 * 1024:
                break
            if evict_orphans_only:
                if metadata.get("snapshot_id"):
                    break
                # Re-verify sidecar did not appear concurrently while unlocked.
                if self._read_metadata(metadata_path).get("snapshot_id"):
                    continue
            try:
                archive_path.unlink()
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning(f"Failed to delete snapshot archive {archive_path}: {exc}")
                break

            deleted.append(metadata.get("snapshot_id"))
            total_size -= metadata["size_bytes"]
            try:
                metadata_path.unlink(missing_ok=True)
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning(f"Failed to delete snapshot metadata {metadata_path}: {exc}")

        if remove_empty_dirs:
            for snapshot_dir in snapshot_dirs:
                with contextlib.suppress(_SNAPSHOTS_NONCRITICAL_EXCEPTIONS):
                    if snapshot_dir.exists() and not any(snapshot_dir.iterdir()):
                        snapshot_dir.rmdir()
        return deleted

    def _quota_groups(self, root: Path) -> list[tuple[str | None, list[Path]]]:
        """Group by hashed storage name, retaining the raw session lock key when known."""
        groups: dict[str, list[Path]] = {}
        raw_ids: dict[str, str] = {}
        for directory in root.iterdir():
            try:
                if (
                    directory.is_symlink()
                    or not directory.is_dir()
                    or not _SAFE_SNAPSHOT_COMPONENT_RE.fullmatch(directory.name)
                ):
                    continue
                entries = self._quota_entries_for_directory(directory)
                if not entries:
                    continue
                if _HASHED_SESSION_DIR.fullmatch(directory.name):
                    key = directory.name
                    for metadata, _, _ in entries:
                        raw_id = str(metadata.get("session_id") or "").strip()
                        if not _SAFE_SNAPSHOT_COMPONENT_RE.fullmatch(raw_id):
                            continue
                        try:
                            if self._snapshot_dir(raw_id) == directory:
                                raw_ids[key] = raw_id
                                break
                        except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
                            logger.debug("Skipping unresolvable snapshot dir for {}: {}", raw_id, exc)
                else:
                    # Unknown directories must not become eviction targets solely by containing a tarball.
                    key = self._safe_storage_component(directory.name, label="session_id")
                    if not any(
                        metadata.get("session_id") == directory.name or archive.name.startswith("snap-")
                        for metadata, archive, _ in entries
                    ):
                        continue
                    raw_ids[key] = directory.name
                groups.setdefault(key, []).append(directory)
            except _SNAPSHOTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Skipping snapshot directory {} during quota scan: {}", directory, exc)
                continue
        return [(raw_ids.get(key), directories) for key, directories in groups.items()]

    def enforce_quota_all_sessions(
        self,
        *,
        max_snapshots: int = 10,
        max_size_mb: int = 256,
        lock_session: Callable[[str], contextlib.AbstractContextManager[None]] | None = None,
    ) -> dict[str, int]:
        """Enforce snapshot quotas for all session snapshot directories."""
        scanned_sessions = 0
        evicted_sessions = 0
        deleted_snapshots = 0
        root = Path(self.storage_path).resolve(strict=False)
        if not root.exists():
            return {
                "scanned_sessions": 0,
                "evicted_sessions": 0,
                "deleted_snapshots": 0,
            }
        with contextlib.suppress(_SNAPSHOTS_NONCRITICAL_EXCEPTIONS):
            for raw_session_id, snapshot_dirs in self._quota_groups(root):
                scanned_sessions += 1
                unlocked_orphan_only = lock_session is not None and raw_session_id is None
                lock_context = (
                    lock_session(raw_session_id)
                    if lock_session is not None and raw_session_id is not None
                    else contextlib.nullcontext()
                )
                with lock_context:
                    deleted = self._enforce_quota_for_directories(
                        snapshot_dirs,
                        max_snapshots=max_snapshots,
                        max_size_mb=max_size_mb,
                        evict_orphans_only=unlocked_orphan_only,
                        remove_empty_dirs=not unlocked_orphan_only,
                    )
                if deleted:
                    evicted_sessions += 1
                    deleted_snapshots += len(deleted)

        return {
            "scanned_sessions": int(scanned_sessions),
            "evicted_sessions": int(evicted_sessions),
            "deleted_snapshots": int(deleted_snapshots),
        }
