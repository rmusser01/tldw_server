"""Cross-process read guards for published Audio Studio section allocations."""

import errno
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = (
            ("internal", ctypes.c_size_t),
            ("internal_high", ctypes.c_size_t),
            ("offset", wintypes.DWORD),
            ("offset_high", wintypes.DWORD),
            ("event", wintypes.HANDLE),
        )

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _lock_file = _kernel32.LockFileEx
    _lock_file.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _lock_file.restype = wintypes.BOOL
    _unlock_file = _kernel32.UnlockFileEx
    _unlock_file.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped),
    ]
    _unlock_file.restype = wintypes.BOOL
else:
    import fcntl


@contextmanager
def audio_studio_artifact_read_lock(root: Path, allocation_id: str, *, exclusive: bool = False) -> Iterator[None]:
    """Share an allocation with readers or raise BlockingIOError when an exclusive lock conflicts."""
    if re.fullmatch(r"[0-9a-f]{32}", allocation_id) is None:
        raise ValueError("invalid_audio_studio_allocation_id")
    # Keep the sidecar so later callers always acquire the same file identity.
    path = root / f"{allocation_id}.read.lock"
    if sys.platform == "win32" and path.resolve() != root.resolve() / path.name:
        raise OSError(errno.EINVAL, "invalid_audio_studio_read_guard")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if sys.platform == "win32":
            handle = msvcrt.get_osfhandle(fd)
            overlapped = _Overlapped()
            flags = 0x1 | (0x2 if exclusive else 0)  # LOCKFILE_FAIL_IMMEDIATELY | LOCKFILE_EXCLUSIVE_LOCK
            if not _lock_file(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
                error = ctypes.get_last_error()
                if error == 33:  # ERROR_LOCK_VIOLATION
                    raise BlockingIOError(errno.EAGAIN, "audio_studio_allocation_busy")
                raise ctypes.WinError(error)
            try:
                yield
            finally:
                if not _unlock_file(handle, 0, 1, 0, ctypes.byref(overlapped)):
                    raise ctypes.WinError(ctypes.get_last_error())
        else:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
            except PermissionError as exc:
                if exc.errno != errno.EACCES:
                    raise
                raise BlockingIOError(errno.EAGAIN, "audio_studio_allocation_busy") from exc
            yield
    finally:
        os.close(fd)
