"""Publish verified setup model assets under their existing configured paths."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock

AssetKind = Literal["file", "tree"]


def _raise_walk_error(error: OSError) -> None:
    raise error


def _entries(root: Path) -> Iterator[Path]:
    """Surface enumeration errors before a partial source or operator tree can be committed."""
    for parent, directories, files in root.walk(on_error=_raise_walk_error):
        for name in directories:
            yield parent / name
        for name in files:
            yield parent / name


def _inventory(path: Path, kind: AssetKind, *, tracked: dict[str, int] | None = None) -> dict[str, int]:
    """Measure the source or staged artifact, allowing Hub cache file links."""
    if kind == "file":
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("Setup model download did not produce a nonempty file")
        return {"": path.stat().st_size}
    if not path.is_dir():
        raise FileNotFoundError(f"Setup model directory missing from snapshot: {path.name}")
    files = {}
    for entry in _entries(path):
        relative = entry.relative_to(path).as_posix()
        if tracked is not None and relative not in tracked:
            continue
        if entry.is_dir() and not entry.is_symlink():
            continue
        if not entry.is_file():
            raise ValueError("Setup model tree contains an unsupported entry")
        files[relative] = entry.stat().st_size
    if not any(files.values()):
        raise ValueError("Setup model download produced an empty directory")
    return files


def _windows_exchange(staged: Path, destination: Path) -> None:
    """Move the old and new NTFS trees in one transaction on supporting volumes."""
    if sys.platform != "win32":
        raise OSError(errno.ENOTSUP, "Transactional model exchange requires Windows")
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ktm = ctypes.WinDLL("KtmW32", use_last_error=True)
    create = ktm.CreateTransaction
    create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *([wintypes.DWORD] * 4), wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    move = kernel.MoveFileTransactedW
    move.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    move.restype = wintypes.BOOL
    commit = ktm.CommitTransaction
    commit.argtypes = [wintypes.HANDLE]
    commit.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL

    transaction = create(None, None, 0, 0, 0, 0, None)
    if not transaction or transaction == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        previous = staged.parent / "previous"
        if not move(str(destination), str(previous), None, None, 0, transaction):
            raise ctypes.WinError(ctypes.get_last_error())
        if not move(str(staged), str(destination), None, None, 0, transaction):
            raise ctypes.WinError(ctypes.get_last_error())
        if not commit(transaction):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        # Closing the last transaction handle rolls back an uncommitted transaction.
        close(transaction)


def _exchange(staged: Path, destination: Path) -> None:
    """Keep a populated directory reachable until a complete replacement becomes visible."""
    if sys.platform == "win32":
        _windows_exchange(staged, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(staged), os.fsencode(destination)
    result: int
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(old, new, 2)  # RENAME_SWAP
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, old, -100, new, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError(errno.ENOTSUP, "Atomic setup directory exchange is unavailable")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def _visible_record(destination: Path, receipt: Path) -> dict | None:
    """Bind inventories to the visible inode so a separately installed operator model stays usable."""
    if not destination.exists() or not receipt.exists():
        return None
    try:
        manifest = json.loads(receipt.read_text(encoding="utf-8"))
        if manifest["version"] != 1 or not isinstance(manifest["assets"], list):
            raise ValueError("Unrecognized inventory format")
        stat = destination.stat()
        for record in manifest["assets"]:
            if not isinstance(record, dict):
                raise ValueError("Invalid asset record")
            if record["identity"] == [stat.st_dev, stat.st_ino]:
                sizes = record["files"]
                if not isinstance(record["source"], dict) or not isinstance(sizes, dict) or not sizes:
                    raise ValueError("Invalid asset fields")
                if any(type(size) is not int or size < 0 for size in sizes.values()):
                    raise ValueError("Invalid asset size")
                return record
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Unreadable setup asset inventory. Force a download to replace it.") from exc
    return None


def _can_reuse(destination: Path, kind: AssetKind, source: dict, record: dict | None) -> bool:
    if record is None:
        # Pre-upgrade assets and independently replaced operator files have no recorded inventory.
        if kind == "file":
            return destination.is_file() and destination.stat().st_size > 0
        return destination.is_dir() and any(destination.iterdir())
    if record["source"] != source:
        raise ValueError("Setup asset source changed. Force a download to replace the installed model.")
    expected = record["files"]
    try:
        actual = _inventory(destination, kind, tracked=expected)
    except (FileNotFoundError, ValueError):
        return False
    return all(actual.get(name) == size for name, size in expected.items())


_STAGE_OWNER = b"tldw-setup-asset-v1"


def _preserve_additions(old: Path, staged: Path, managed: dict[str, int]) -> None:
    """Carry operator additions forward when repairing a previously managed directory."""
    for entry in _entries(old):
        relative = entry.relative_to(old)
        if relative.as_posix() in managed:
            continue
        target = staged / relative
        if entry.is_dir() and not entry.is_symlink():
            if target.is_symlink() or (target.exists() and not target.is_dir()):
                raise ValueError(f"Operator asset conflicts with a new source entry: {relative}")
            if target.parent.is_symlink() or not target.parent.is_dir():
                raise ValueError(f"Operator asset conflicts with a new source entry: {relative}")
            target.mkdir(exist_ok=True)
        elif target.exists() or target.is_symlink():
            raise ValueError(f"Operator asset conflicts with a new source entry: {relative}")
        elif entry.is_symlink():
            if target.parent.is_symlink() or not target.parent.is_dir():
                raise ValueError(f"Operator asset conflicts with a new source entry: {relative}")
            target.symlink_to(os.readlink(entry), target_is_directory=entry.is_dir())
        elif entry.is_file():
            if target.parent.is_symlink() or not target.parent.is_dir():
                raise ValueError(f"Operator asset conflicts with a new source entry: {relative}")
            shutil.copy2(entry, target)
        else:
            raise ValueError(f"Cannot preserve special operator asset: {relative}")


def _exchange_preserving_readers(staged: Path, destination: Path) -> None:
    """Keep one displaced POSIX tree for readers that opened it before the exchange."""
    state = staged.parent.parent
    owner = b"tldw-setup-previous-v1"
    for previous in state.glob("*.previous"):
        marker = previous / "setup-owner"
        if previous.is_symlink() or marker.is_symlink():
            continue
        try:
            if marker.is_file() and marker.stat().st_size == len(owner) and marker.read_bytes() == owner:
                shutil.rmtree(previous)
        except OSError:
            continue

    # Prepare the exchange outside the temporary stage. Even a process exit immediately
    # after the swap must leave the old directory entries intact for open handles.
    previous = Path(tempfile.mkdtemp(dir=state, suffix=".previous"))
    incoming = previous / "asset"
    try:
        (previous / "setup-owner").write_bytes(owner)
        staged.rename(incoming)
        _exchange(incoming, destination)
    except OSError:
        shutil.rmtree(previous)
        raise


def _publish_tree(staged: Path, destination: Path) -> None:
    if destination.is_dir() and not any(destination.iterdir()):
        # POSIX replaces an empty directory. Windows requires an empty target to be removed first.
        if os.name == "nt":
            destination.rmdir()
            try:
                staged.rename(destination)
            except OSError:
                destination.mkdir(exist_ok=True)
                raise
            return
        os.replace(staged, destination)
    elif destination.exists():
        if os.name == "posix":
            _exchange_preserving_readers(staged, destination)
        else:
            _exchange(staged, destination)
    else:
        os.replace(staged, destination)


def publish_setup_asset(
    destination: Path,
    kind: AssetKind,
    *,
    repo_id: str,
    name: str,
    revision: str | None,
    force: bool,
    download: Callable[[Path], Path],
) -> None:
    """Stage and verify one Hub artifact, then publish it while holding the destination's native lock."""
    if destination.name in {"", ".", ".."}:
        raise ValueError("Setup asset requires a named file or directory")
    destination = destination.absolute()
    state = destination.parent / ".tldw-setup-assets" / destination.name
    if destination.name.casefold() == ".tldw-setup-assets" or state.parent.is_symlink() or state.is_symlink():
        raise ValueError("Setup asset metadata requires its own local directory")
    receipt = state / "inventory.json"
    source = {"repo_id": repo_id, "name": name, "revision": revision, "kind": kind}
    # Use a healthy read-only installation without creating a lock. Check again after acquiring it.
    if not force and not any(state.glob("*.stage")):
        if _can_reuse(destination, kind, source, _visible_record(destination, receipt)):
            return
    with FileLock(state / "publish.lock", timeout=900):
        # Only reclaim a stage bearing our ownership marker, under the same native lock.
        for orphan in state.glob("*.stage"):
            marker = orphan / "setup-owner"
            if orphan.is_symlink() or marker.is_symlink():
                continue
            try:
                if (
                    marker.is_file()
                    and marker.stat().st_size == len(_STAGE_OWNER)
                    and marker.read_bytes() == _STAGE_OWNER
                ):
                    shutil.rmtree(orphan)
            except OSError:
                continue
        try:
            prior = _visible_record(destination, receipt)
        except ValueError:
            if not force:
                raise
            prior = None
        if not force and _can_reuse(destination, kind, source, prior):
            return
        if destination.is_symlink():
            raise ValueError("Setup cannot replace a configured symbolic link; choose its model destination")
        if kind == "file" and destination.is_dir():
            raise ValueError("Setup model file path already exists as a directory")
        if kind == "tree" and destination.exists() and not destination.is_dir():
            raise ValueError("Setup model directory path already exists as a file")
        with tempfile.TemporaryDirectory(dir=state, suffix=".stage") as temp:
            work = Path(temp)
            (work / "setup-owner").write_bytes(_STAGE_OWNER)
            staged = work / "asset"
            source_path = download(work)
            expected = _inventory(source_path, kind)
            if kind == "file":
                shutil.copy2(source_path, staged)
            else:
                shutil.copytree(source_path, staged)
            if _inventory(staged, kind) != expected:
                raise ValueError("Staged setup model does not match the downloaded file inventory")
            if kind == "tree" and prior is not None and not force:
                _preserve_additions(destination, staged, prior["files"])
            stat = staged.stat()
            current = {"source": source, "identity": [stat.st_dev, stat.st_ino], "files": expected}
            # Publishing both identities first lets either side of an interrupted rename be validated.
            assets = [prior, current] if prior is not None else [current]
            metadata = work / "inventory.json"
            metadata.write_text(json.dumps({"version": 1, "assets": assets}), encoding="utf-8")
            metadata.replace(receipt)
            if kind == "tree":
                _publish_tree(staged, destination)
            else:
                os.replace(staged, destination)
