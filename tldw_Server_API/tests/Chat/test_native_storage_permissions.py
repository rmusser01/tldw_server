"""Qualify descriptor permissions on disposable APFS storage."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.tests.Chat.test_native_storage_candidate import (
    _GUARD,
    _NAMESPACE,
    _RECEIPT,
    _UPLOAD,
    _registration,
)
from tldw_Server_API.tests.Chat.test_native_storage_provisioning import _fresh_root
from tldw_Server_API.tests.Chat.test_native_storage_provisioning import pytestmark as pytestmark
from tldw_Server_API.tests.Chat.test_native_storage_publication import (
    _KEY,
    _PUBLICATION,
    _SCRATCH,
    _interrupt_payload,
    _publish,
)
from tldw_Server_API.tests.Chat.test_native_storage_reclamation import _reclaim

_MISMATCH = "native_storage_identity_mismatch"
_UNAVAILABLE = "native_authority_unavailable"
_MNT_IGNORE_OWNERSHIP = 0x00200000


def _add_acl(path: Path, rule: str) -> None:
    """Change a fixture's extended permissions while keeping its POSIX mode."""
    mode = stat.S_IMODE(path.stat().st_mode)
    subprocess.run(["/bin/chmod", "+a", rule, str(path)], check=True, capture_output=True)
    assert stat.S_IMODE(path.stat().st_mode) == mode


def test_enrollment_refuses_inherited_allow_acl_on_private_parent(tmp_path):
    container = tmp_path / "container"
    container.mkdir(mode=0o700)
    _add_acl(
        container, "user:nobody allow add_file,add_subdirectory,delete_child,directory_inherit,file_inherit",
    )
    parent = container / "configured"
    parent.mkdir(mode=0o700)
    root = parent / "chat_assets"
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        _fresh_root(root)
    assert not root.exists()


def test_enrollment_and_recheck_allow_deny_only_acl(tmp_path):
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import verify_native_storage_root

    parent = tmp_path / "configured"
    parent.mkdir(mode=0o700)
    _add_acl(parent, "user:nobody deny delete")
    authority = _fresh_root(parent / "chat_assets")
    _add_acl(authority.root / "_uploads", "user:nobody deny delete")
    verify_native_storage_root(authority)
    with _registration(authority) as registration:
        assert registration


@pytest.mark.parametrize("path", [".", "..", ".native/authority.json", "_locks/native-candidates", "blobs/v2"])
def test_original_root_recheck_rejects_allow_after_a_deny_entry(tmp_path, path):
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import verify_native_storage_root

    authority = _fresh_root(tmp_path / "chat_assets")
    managed = authority.root / path
    _add_acl(managed, "user:nobody deny delete")
    _add_acl(managed, "user:nobody allow writesecurity")

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        verify_native_storage_root(authority)


@pytest.mark.parametrize("path", [_GUARD, _UPLOAD, _NAMESPACE, _RECEIPT, _SCRATCH, _PUBLICATION])
def test_publication_refuses_original_entries_with_allow_acl(tmp_path, monkeypatch, path):
    authority = _fresh_root(tmp_path / "chat_assets")
    with _registration(authority) as registration:
        pass
    if path in (_SCRATCH, _PUBLICATION):
        _interrupt_payload(authority, registration, monkeypatch)
    original = authority.root / path
    original_inode = original.stat().st_ino
    _add_acl(original, "user:nobody allow writesecurity")
    reports = []

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _publish(authority, registration, on_mismatch=lambda: reports.append(True)):
            pytest.fail("unsafe permissions accepted")
    assert reports == [True]
    assert original.stat().st_ino == original_inode
    assert not (authority.root / _KEY).exists()


def test_reclamation_refuses_allow_acl_on_original_final(tmp_path):
    authority = _fresh_root(tmp_path / "chat_assets")
    with _registration(authority) as registration:
        pass
    with _publish(authority, registration) as prepared:
        pass
    final = authority.root / _KEY
    original_inode = final.stat().st_ino
    _add_acl(final, "user:nobody allow write")
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _reclaim(authority, registration, prepared, on_mismatch=lambda: reports.append(True)):
            pytest.fail("unsafe reclamation acknowledged")
    assert reports == [True]
    assert final.stat().st_ino == original_inode


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("known_flags", [False, True])
def test_volume_ownership_is_required_on_the_pinned_directory(tmp_path, monkeypatch, existing, known_flags):
    from tldw_Server_API.app.core.Chat import native_storage_provisioning as provisioning

    root = tmp_path / "chat_assets"
    authority = _fresh_root(root) if existing else None
    inspected = []

    def mount_flags(fd):
        inspected.append(os.fstat(fd).st_ino)
        if not known_flags:
            raise NativeStorageUnavailable(_UNAVAILABLE)
        return _MNT_IGNORE_OWNERSHIP

    monkeypatch.setattr(provisioning, "_darwin_mount_flags", mount_flags, raising=False)
    if authority is None:
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            _fresh_root(root)
        assert inspected == [tmp_path.stat().st_ino]
        assert not root.exists()
    else:
        with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
            provisioning.verify_native_storage_root(authority)
        assert inspected == [root.stat().st_ino]
