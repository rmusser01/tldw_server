"""Explicit physical setup and noncreating verification of the original chat root."""

from __future__ import annotations

import asyncio
import hashlib
import os
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO

import psutil
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, NativeStorageUnavailable
from tldw_Server_API.app.core.Storage.native_storage_authority import NativeStorageAuthority, managed_native_root
from tldw_Server_API.app.core.Sync.v2.blob_store import (
    _lock_file_at,
    _open_directory_chain,
    _open_target_at,
    _require_native_storage_capabilities,
    _same_inode,
)

_IDENTITY_MISMATCH = "native_storage_identity_mismatch"
_UNAVAILABLE = "native_authority_unavailable"
_INVENTORY_UNPROVEN = "native_authority_inventory_unproven"
_MARKER = ".native/authority.json"
_DIRECTORIES = (".native", "_locks", "_locks/native-candidates", "_uploads", "blobs", "blobs/v2")
_PERMANENT = (*_DIRECTORIES, _MARKER)


def _require_supported_root() -> None:
    """Use the locally qualified filesystem and descriptor primitives."""
    if sys.platform != "darwin" or os.scandir not in os.supports_fd:
        raise NativeStorageUnavailable(_UNAVAILABLE)
    try:
        _require_native_storage_capabilities()
    except ValueError as exc:
        raise NativeStorageUnavailable(_UNAVAILABLE) from exc


def _qualified_filesystem(path: Path, device: int) -> str:
    partitions = psutil.disk_partitions(all=True)
    if any(Path(p.mountpoint) != path and Path(p.mountpoint).is_relative_to(path) for p in partitions):
        raise NativeStorageUnavailable(_UNAVAILABLE)
    matches = [p for p in partitions if path.is_relative_to(Path(p.mountpoint))]
    if not matches:
        raise NativeStorageUnavailable(_UNAVAILABLE)
    longest = max(len(Path(p.mountpoint).parts) for p in matches)
    closest = [p for p in matches if len(Path(p.mountpoint).parts) == longest]
    if len(closest) != 1:
        raise NativeStorageUnavailable(_UNAVAILABLE)
    mount = closest[0]
    if (
        mount.fstype != "apfs" or "local" not in mount.opts.split(",")
        or os.stat(mount.mountpoint, follow_symlinks=False).st_dev != device
    ):
        raise NativeStorageUnavailable(_UNAVAILABLE)
    return mount.fstype


def _require_owned(node: os.stat_result, *, directory: bool) -> None:
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        node.st_uid != os.geteuid() or node.st_mode & 0o022
        or not kind(node.st_mode) or (not directory and node.st_nlink != 1)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


class _PinnedTree:
    """Keep each opened path component bound to its original parent descriptor."""

    def __init__(self, stack: ExitStack, parent: Path) -> None:
        if not parent.is_absolute() or ".." in parent.parts:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        self._stack = stack
        self._bound: list[tuple[int, int, str, os.stat_result]] = []
        base = stack.enter_context(_open_directory_chain(Path(parent.anchor), (), create=False))
        for name in parent.parts[1:]:
            base = self.directory(base, name)
        self.parent = base

    def _pin(self, fd: int, parent: int, name: str) -> int:
        facts = os.fstat(fd)
        if not _same_inode(facts, os.stat(name, dir_fd=parent, follow_symlinks=False)):
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        self._bound.append((fd, parent, name, facts))
        return fd

    def directory(self, parent: int, name: str) -> int:
        return self._pin(
            self._stack.enter_context(_open_directory_chain(parent, (name,), create=False)), parent, name,
        )

    def create_file(self, parent: int, name: str) -> int:
        """Create a private new file and retain its binding until the tree is closed."""
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open(name, flags, 0o600, dir_fd=parent)
        self._stack.callback(os.close, fd)
        return self._pin(fd, parent, name)

    def open_file(self, parent: int, name: str) -> BinaryIO:
        """Open a regular file without following links or blocking on special files."""
        handle = self._stack.enter_context(_open_target_at(parent, name))
        self._pin(handle.fileno(), parent, name)
        return handle

    def lock_existing(self, parent: int, name: str) -> int:
        """Keep the same candidate lock used by the existing byte adapter."""
        fd = self._stack.enter_context(_lock_file_at(parent, name, timeout=10, create=False))
        return self._pin(fd, parent, name)

    def recheck(self) -> None:
        for fd, parent, name, facts in self._bound:
            if not _same_inode(facts, os.fstat(fd)) or not _same_inode(
                facts, os.stat(name, dir_fd=parent, follow_symlinks=False)
            ):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _marker_bytes(authority: NativeStorageAuthority) -> bytes:
    return execution_json({
        "marker_version": "native-authority-marker-v1",
        "authority_id": authority.authority_id,
        "root_generation": authority.root_generation,
        "host_id": authority.host_id,
        "user_id": authority.user_id,
        "user_pool_id": authority.user_pool_id,
        "canonical_root": str(authority.root),
        "inventory_digest": authority.inventory_digest,
        "root_device": authority.root_device,
        "root_inode": authority.root_inode,
    }).encode("utf-8")


def _require_contents(directory: int, *names: str) -> None:
    expected = set(names)
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name not in expected:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            expected.remove(entry.name)
    if expected:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _identity(fd: int, root_device: int, *, directory: bool) -> tuple[int, int]:
    opened = os.fstat(fd)
    _require_owned(opened, directory=directory)
    if opened.st_dev != root_device:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    return opened.st_dev, opened.st_ino


def _open_permanent_directories(tree: _PinnedTree, root_fd: int, *, create: bool) -> dict[str, int]:
    children = {"": root_fd}
    for path in _DIRECTORIES:
        parent, _, name = path.rpartition("/")
        if create:
            os.mkdir(name, 0o700, dir_fd=children[parent])
        children[path] = tree.directory(children[parent], name)
    return children


def _create_native_storage_root(
    *,
    root: Path,
    subject: FrozenChatSubject,
    host_id: str,
    authority_id: str,
    root_generation: str,
    inventory_digest: str,
) -> NativeStorageAuthority:
    """Persist the marker and layout after the caller commits the fresh registry intent."""
    _require_supported_root()
    try:
        with ExitStack() as stack:
            tree = _PinnedTree(stack, root.parent)
            parent = os.fstat(tree.parent)
            _require_owned(parent, directory=True)
            _qualified_filesystem(root.parent, parent.st_dev)
            try:
                os.mkdir(root.name, 0o700, dir_fd=tree.parent)
            except FileExistsError:
                pass
            root_fd = tree.directory(tree.parent, root.name)
            root_device, root_inode = _identity(root_fd, parent.st_dev, directory=True)
            filesystem = _qualified_filesystem(root, root_device)
            _require_contents(root_fd)
            children = _open_permanent_directories(tree, root_fd, create=True)
            marker = tree.create_file(children[".native"], "authority.json")
            identities = tuple(
                (path, *_identity(children[path], root_device, directory=True)) for path in _DIRECTORIES
            ) + ((_MARKER, *_identity(marker, root_device, directory=False)),)
            authority = NativeStorageAuthority(
                authority_id, root_generation, host_id, subject.user_id, subject.user_pool_id,
                root, filesystem, root_device, root_inode, identities, inventory_digest,
            )
            pending = memoryview(_marker_bytes(authority))
            while pending:
                written = os.write(marker, pending)
                if written == 0:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                pending = pending[written:]
            os.fsync(marker)
            for fd in (*reversed(children.values()), tree.parent):
                os.fsync(fd)
            _require_contents(root_fd, ".native", "_locks", "_uploads", "blobs")
            _require_contents(children[".native"], "authority.json")
            _require_contents(children["_locks"], "native-candidates")
            _require_contents(children["blobs"], "v2")
            for path in ("_locks/native-candidates", "_uploads", "blobs/v2"):
                _require_contents(children[path])
            tree.recheck()
            verify_native_storage_root(authority)
            return authority
    except (OSError, ValueError, psutil.Error):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None


@contextmanager
def _physical_errors() -> Iterator[None]:
    """Normalize filesystem failures without intercepting caller admission or commit errors."""
    try:
        yield
    except (OSError, ValueError, psutil.Error):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None


@contextmanager
def _open_verified_native_storage_root(
    authority: NativeStorageAuthority,
) -> Iterator[tuple[_PinnedTree, dict[str, int], Callable[[], None]]]:
    """Pin the original authority and expose a fresh check of its marker and every binding."""
    _require_supported_root()
    with ExitStack() as stack:
        with _physical_errors():
            if tuple(name for name, _, _ in authority.permanent_identities) != _PERMANENT:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            root = authority.root
            tree = _PinnedTree(stack, root.parent)
            root_fd = tree.directory(tree.parent, root.name)

            def check_root() -> None:
                _require_owned(os.fstat(tree.parent), directory=True)
                if _identity(root_fd, authority.root_device, directory=True) != (
                    authority.root_device, authority.root_inode,
                ):
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                try:
                    filesystem = _qualified_filesystem(root, authority.root_device)
                except NativeStorageUnavailable:
                    # This root already qualified at enrollment. Losing that
                    # topology invalidates its recorded physical identity.
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None
                if filesystem != authority.filesystem_type:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

            check_root()
            children = _open_permanent_directories(tree, root_fd, create=False)
            marker = tree.open_file(children[".native"], "authority.json").fileno()
            expected = _marker_bytes(authority)

            def check() -> None:
                check_root()
                for path, device, inode in authority.permanent_identities:
                    fd = marker if path == _MARKER else children[path]
                    if _identity(fd, authority.root_device, directory=path != _MARKER) != (device, inode):
                        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                if os.pread(marker, len(expected) + 1, 0) != expected:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                tree.recheck()

            check()
        yield tree, children, check


def verify_native_storage_root(authority: NativeStorageAuthority) -> None:
    """Reopen the exact enrolled marker and original layout without creating paths."""
    with _open_verified_native_storage_root(authority):
        pass


async def _create_after_intent(
    root: Path,
    subject: FrozenChatSubject,
    host_id: str,
    authority_id: str,
    generation: str,
    inventory_digest: str,
    require_current_configuration: Callable[[], None],
) -> NativeStorageAuthority:
    def create() -> NativeStorageAuthority:
        require_current_configuration()
        if managed_native_root(subject.user_id) != root:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        return _create_native_storage_root(
            root=root, subject=subject, host_id=host_id, authority_id=authority_id, root_generation=generation,
            inventory_digest=inventory_digest,
        )

    worker = asyncio.create_task(asyncio.to_thread(create))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Keep filesystem effects inside the explicit setup call's lifetime.
        while not worker.done():
            try:
                await asyncio.wait({worker})
            except asyncio.CancelledError:
                continue
        if not worker.cancelled() and (error := worker.exception()) is not None:
            logger.debug("Cancelled native root setup settled (error_type={})", type(error).__name__)
        raise


async def require_ready_native_storage_root(
    native: AuthnzNativeStorageRepo, subject: FrozenChatSubject, authority: NativeStorageAuthority,
) -> None:
    """Verify the enrolled root and retain a blocker if its original identity is lost."""
    try:
        await asyncio.to_thread(verify_native_storage_root, authority)
    except NativeStorageUnavailable:
        await native.block_authority(subject=subject, authority_id=authority.authority_id, code=_IDENTITY_MISMATCH)
        raise


async def provision_native_storage(
    *,
    subject: FrozenChatSubject,
    host_id: str,
    native: AuthnzNativeStorageRepo,
    confirm_drained: bool = False,
    inventory_role: str | None = None,
) -> NativeStorageAuthority:
    """Enroll a fresh root during explicit drained setup, or verify a ready replay."""
    if not isinstance(subject, FrozenChatSubject):
        raise NativeStorageUnavailable("native_authority_subject_mismatch")
    root = managed_native_root(subject.user_id)
    ready = await native.find_ready_authority(host_id=host_id, canonical_root=str(root), subject=subject)
    if ready is not None:
        await require_ready_native_storage_root(native, subject, ready)
        return ready
    if confirm_drained is not True:
        raise NativeStorageUnavailable(_INVENTORY_UNPROVEN)
    _require_supported_root()
    from .native_storage_inventory import inventory_native_catalogs_for_provisioning

    inventory, require_current_configuration = await inventory_native_catalogs_for_provisioning(
        subject=subject, host_id=host_id, native=native, inventory_role=inventory_role,
    )
    # Only the transaction that inserts the original intent can create files.
    require_current_configuration()
    authority_id, generation = await native.begin_authority_provisioning(
        host_id=host_id, canonical_root=str(root), subject=subject, inventory_json=inventory, require_new=True,
    )
    try:
        created = await _create_after_intent(
            root, subject, host_id, authority_id, generation, hashlib.sha256(inventory.encode("utf-8")).hexdigest(),
            require_current_configuration,
        )
        require_current_configuration()
        if managed_native_root(subject.user_id) != root:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        ready = await native.finish_authority_provisioning(
            subject=subject, authority_id=authority_id, root_generation=generation,
            filesystem_type=created.filesystem_type, root_device=created.root_device, root_inode=created.root_inode,
            permanent_identities=created.permanent_identities,
        )
        if ready != created:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        await asyncio.to_thread(verify_native_storage_root, ready)
        require_current_configuration()
        return ready
    except NativeStorageUnavailable as exc:
        code = _INVENTORY_UNPROVEN if str(exc) == _INVENTORY_UNPROVEN else _IDENTITY_MISMATCH
        await native.block_authority(subject=subject, authority_id=authority_id, code=code)
        raise
