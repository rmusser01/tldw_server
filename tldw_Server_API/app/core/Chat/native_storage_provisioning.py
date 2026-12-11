"""Explicit physical setup and noncreating verification of the original chat root."""

from __future__ import annotations

import asyncio
import ctypes
import errno
import hashlib
import os
import stat
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from functools import cache
from pathlib import Path
from typing import BinaryIO

import psutil
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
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
_ACL_TYPE_EXTENDED = 0x00000100
_ACL_EXTENDED_DENY = 2
_ACL_FIRST_ENTRY = 0
_ACL_NEXT_ENTRY = -1
_ACL_MAX_ENTRIES = 128
_ATTR_VOL_MOUNTFLAGS = 0x00004000
_ATTR_VOL_INFO = 0x80000000
_MNT_IGNORE_OWNERSHIP = 0x00200000


class _DarwinAttrList(ctypes.Structure):
    """LP64 Darwin attribute request layout from sys/attr.h."""

    _fields_ = [
        ("bitmapcount", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
        ("commonattr", ctypes.c_uint32),
        ("volattr", ctypes.c_uint32),
        ("dirattr", ctypes.c_uint32),
        ("fileattr", ctypes.c_uint32),
        ("forkattr", ctypes.c_uint32),
    ]


@cache
def _darwin_storage_api() -> ctypes.CDLL:
    """Bind the native read-only permission queries for the qualified host."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.acl_get_fd_np.argtypes = (ctypes.c_int, ctypes.c_uint)
        libc.acl_get_fd_np.restype = ctypes.c_void_p
        libc.acl_valid.argtypes = (ctypes.c_void_p,)
        libc.acl_get_entry.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
        libc.acl_get_tag_type.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint))
        libc.acl_free.argtypes = (ctypes.c_void_p,)
        libc.fgetattrlist.argtypes = (
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint,
        )
    except (AttributeError, OSError):
        raise NativeStorageUnavailable(_UNAVAILABLE) from None
    return libc


def _darwin_mount_flags(fd: int) -> int:
    """Read the actual volume's kernel mount flags from an anchored descriptor."""
    request = _DarwinAttrList(bitmapcount=5, volattr=_ATTR_VOL_INFO | _ATTR_VOL_MOUNTFLAGS)
    result = (ctypes.c_uint32 * 2)()
    size = ctypes.sizeof(result)
    if _darwin_storage_api().fgetattrlist(fd, ctypes.byref(request), result, size, 0) != 0 or result[0] != size:
        raise NativeStorageUnavailable(_UNAVAILABLE)
    return result[1]


def _require_private_acl(fd: int) -> None:
    """Allow an absent or deny-only Darwin extended ACL."""
    libc = _darwin_storage_api()
    ctypes.set_errno(0)
    acl = libc.acl_get_fd_np(fd, _ACL_TYPE_EXTENDED)
    if not acl:
        # Darwin filesec_get_property reports an absent ACL as ENOENT.
        if ctypes.get_errno() == errno.ENOENT:
            return
        raise NativeStorageUnavailable(_UNAVAILABLE)
    try:
        if libc.acl_valid(acl) != 0:
            raise NativeStorageUnavailable(_UNAVAILABLE)
        index = _ACL_FIRST_ENTRY
        for _ in range(_ACL_MAX_ENTRIES + 1):
            entry = ctypes.c_void_p()
            ctypes.set_errno(0)
            status = libc.acl_get_entry(acl, index, ctypes.byref(entry))
            # Darwin uses EINVAL to end iteration on a valid ACL.
            if status == -1 and ctypes.get_errno() == errno.EINVAL:
                return
            tag = ctypes.c_uint()
            if status != 0 or not entry or libc.acl_get_tag_type(entry, ctypes.byref(tag)) != 0:
                raise NativeStorageUnavailable(_UNAVAILABLE)
            if tag.value != _ACL_EXTENDED_DENY:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            index = _ACL_NEXT_ENTRY
        raise NativeStorageUnavailable(_UNAVAILABLE)
    finally:
        libc.acl_free(acl)


def _require_supported_root() -> None:
    """Use the locally qualified filesystem and descriptor primitives."""
    if sys.platform != "darwin" or ctypes.sizeof(ctypes.c_void_p) != 8 or os.scandir not in os.supports_fd:
        raise NativeStorageUnavailable(_UNAVAILABLE)
    try:
        _require_native_storage_capabilities()
    except ValueError as exc:
        raise NativeStorageUnavailable(_UNAVAILABLE) from exc
    _darwin_storage_api()


def _qualified_filesystem(path: Path, fd: int) -> str:
    """Require the original local APFS volume to enforce ownership."""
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
        or os.stat(mount.mountpoint, follow_symlinks=False).st_dev != os.fstat(fd).st_dev
        or _darwin_mount_flags(fd) & _MNT_IGNORE_OWNERSHIP
    ):
        raise NativeStorageUnavailable(_UNAVAILABLE)
    return mount.fstype


def _require_owned(fd: int, *, directory: bool) -> os.stat_result:
    """Check the mode and extended ACL of an original managed descriptor."""
    node = os.fstat(fd)
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        node.st_uid != os.geteuid() or node.st_mode & 0o022
        or not kind(node.st_mode) or (not directory and node.st_nlink != 1)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    _require_private_acl(fd)
    return node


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
    opened = _require_owned(fd, directory=directory)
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
            parent = _require_owned(tree.parent, directory=True)
            _qualified_filesystem(root.parent, tree.parent)
            try:
                os.mkdir(root.name, 0o700, dir_fd=tree.parent)
            except FileExistsError:
                pass
            root_fd = tree.directory(tree.parent, root.name)
            root_device, root_inode = _identity(root_fd, parent.st_dev, directory=True)
            filesystem = _qualified_filesystem(root, root_fd)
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
                _require_owned(tree.parent, directory=True)
                if _identity(root_fd, authority.root_device, directory=True) != (
                    authority.root_device, authority.root_inode,
                ):
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                try:
                    filesystem = _qualified_filesystem(root, root_fd)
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


def verify_reclaimed_native_storage_root(authority: NativeStorageAuthority) -> None:
    """Require empty staging and final namespaces in the pinned enrolled root."""
    with _open_verified_native_storage_root(authority) as (_, directories, check), _physical_errors():
        _require_contents(directories[""], ".native", "_locks", "_uploads", "blobs")
        _require_contents(directories["_locks"], "native-candidates")
        _require_contents(directories["_uploads"])
        _require_contents(directories["blobs"], "v2")
        _require_contents(directories["blobs/v2"])
        check()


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

    inventory, witness = await inventory_native_catalogs_for_provisioning(
        subject=subject, host_id=host_id, native=native, inventory_role=inventory_role,
    )
    # Only the transaction that inserts the original intent can create files.
    witness()
    authority_id, generation = await native.begin_authority_provisioning(
        host_id=host_id, canonical_root=str(root), subject=subject, inventory_json=inventory, require_new=True,
    )

    @asynccontextmanager
    async def block_on_failed_verification() -> AsyncIterator[None]:
        try:
            yield
        except NativeStorageUnavailable as exc:
            code = _INVENTORY_UNPROVEN if str(exc) == _INVENTORY_UNPROVEN else _IDENTITY_MISMATCH
            await await_cancellation_safe_cleanup(
                native.block_authority(subject=subject, authority_id=authority_id, code=code),
            )
            raise

    def verify_ready_seal(ready: NativeStorageAuthority) -> None:
        if ready != created:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        witness()

    async def reconcile_cancelled_seal() -> None:
        async with block_on_failed_verification():
            # Commit can succeed before the driver's cancelled call returns.
            current = await native.read_native_catalog_owner_inventory()
            target = next((row for row in current["authority_locations"] if row["authority_id"] == authority_id), None)
            if target is None:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            if target["state"] == "ready":
                ready = await native.read_ready_authority(host_id=host_id, canonical_root=str(root), subject=subject)
                verify_ready_seal(ready)

    async with block_on_failed_verification():
        created = await _create_after_intent(
            root, subject, host_id, authority_id, generation, hashlib.sha256(inventory.encode("utf-8")).hexdigest(),
            witness,
        )
        await witness.recheck(created)
        witness()
        try:
            ready = await native.finish_authority_provisioning(
                subject=subject, authority_id=authority_id, root_generation=generation,
                filesystem_type=created.filesystem_type, root_device=created.root_device, root_inode=created.root_inode,
                permanent_identities=created.permanent_identities,
            )
        except asyncio.CancelledError:
            try:
                await await_cancellation_safe_cleanup(reconcile_cancelled_seal())
            except NativeStorageUnavailable as exc:
                logger.debug("Cancelled native ready seal settled (error_type={})", type(exc).__name__)
            raise
        verify_ready_seal(ready)
        return ready
