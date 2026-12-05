"""Controlled POSIX metadata never grants native Windows manifest support."""

import json
import os
import runpy
import stat
from pathlib import Path
from secrets import token_urlsafe
from types import SimpleNamespace

import pytest

from tldw_Server_API.tests.Helper_Scripts import _email_probe_manifest_contract as contract

SCRIPT = Path(__file__).resolve().parents[3] / "Docs/Operations/probes/email_million_search_13376.py"


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    monkeypatch.delenv("EMAIL_PROBE_PG_PORT", raising=False)
    path = tmp_path / "private.json"
    data = {
        "host": "127.0.0.1",
        "port": 5434,
        "role": "email_probe_012345abcd",
        "auth_db": "email_auth_012345abcd",
        "content_db": "email_content_012345abcd",
        "password": token_urlsafe(24),
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    path.chmod(0o600)
    validator = runpy.run_path(str(SCRIPT))["_validate_postgres_manifest"]
    return path, data, validator


def test_native_manifest_requires_enforceable_private_mode(manifest):
    """Actual Windows chmod is rejected, not promoted to a private ACL proof."""
    path, data, validator = manifest
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
        assert validator(path) == data
    else:
        with pytest.raises(ValueError, match="private regular file"):
            validator(path)


def test_posix_metadata_contract_is_bound_to_exact_owned_manifest(manifest, tmp_path, monkeypatch):
    path, data, validator = manifest

    class WindowsModePath(type(path)):
        def stat(self, *args, **kwargs):
            metadata = super().stat(*args, **kwargs)
            return os.stat_result((stat.S_IFMT(metadata.st_mode) | 0o666, *metadata[1:]))

    owned = WindowsModePath(path)
    with pytest.raises(ValueError, match="private regular file"):
        validator(owned)
    # Only this helper's host selection changes; the process and pathlib do not.
    monkeypatch.setattr(contract, "os", SimpleNamespace(**(vars(os) | {"name": "nt"})))
    bound = contract.bind_posix_manifest_contract(validator, owned, 0o600)
    assert bound(owned) == data
    other = tmp_path / "unowned.json"
    other.write_text(json.dumps(data), encoding="utf-8")
    other.chmod(0o644)
    with pytest.raises(ValueError, match="private regular file"):
        bound(other)
    assert contract.posix_manifest_metadata(owned, 0o600).read_text(encoding="utf-8") == path.read_text(
        encoding="utf-8"
    )
    assert stat.S_IFMT(contract.posix_manifest_metadata(owned, 0o600).stat().st_mode) == stat.S_IFMT(
        path.stat().st_mode
    )


def test_posix_hosts_keep_real_permission_metadata(manifest, monkeypatch):
    path, _data, validator = manifest
    monkeypatch.setattr(contract, "os", SimpleNamespace(**(vars(os) | {"name": "posix"})))
    path.chmod(0o644)
    assert contract.posix_manifest_metadata(path, 0o600) is path
    with pytest.raises(ValueError, match="private regular file"):
        validator(contract.posix_manifest_metadata(path, 0o600))


@pytest.mark.parametrize("unsafe", ["public", "symlink", "unrelated", "missing_credential"])
def test_modeled_posix_contract_keeps_real_security_rejections(manifest, unsafe):
    path, data, validator = manifest
    permissions = 0o600
    if unsafe == "public":
        permissions = 0o644
    elif unsafe == "symlink":
        target = path.with_name("target.json")
        path.rename(target)
        path.symlink_to(target)
    else:
        data["content_db" if unsafe == "unrelated" else "password"] = "unrelated" if unsafe == "unrelated" else ""
        path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        validator(contract.PosixManifestMetadata(path, permissions))
