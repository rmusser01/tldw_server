"""Regression tests for retro Setup, Config Admin, FileLock, and Wizard fixes (TASK-17898)."""

from __future__ import annotations

import errno
import os
import subprocess  # nosec B404 - mocked subprocess results in unit test
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import config_admin
from tldw_Server_API.app.api.v1.endpoints import setup as setup_ep
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
from tldw_Server_API.app.core.Setup import install_manager as installer
from tldw_Server_API.app.core.Setup import model_asset_publication as pub

pytestmark = pytest.mark.unit


# --- PR #4666: model_asset_publication orphan symlink marker & dir-vs-file collisions ---


def test_orphan_stage_cleanup_skips_symlinked_setup_owner_marker(tmp_path: Path) -> None:
    dest = tmp_path / "model.onnx"
    state = tmp_path / ".tldw-setup-assets" / dest.name
    orphan = state / "stale.stage"
    orphan.mkdir(parents=True)
    outside = tmp_path / "outside-marker"
    outside.write_bytes(pub._STAGE_OWNER)
    (orphan / "setup-owner").symlink_to(outside)

    src = tmp_path / "src.onnx"
    src.write_bytes(b"real-model")

    pub.publish_setup_asset(
        dest,
        "file",
        repo_id="org/repo",
        name="model.onnx",
        revision="rev1",
        force=True,
        download=lambda _work: src,
    )

    assert dest.read_bytes() == b"real-model"
    # Symlinked setup-owner must NOT have been followed to authorize deleting orphan.
    assert orphan.exists()
    assert outside.read_bytes() == pub._STAGE_OWNER


def test_preserve_additions_raises_value_error_on_dir_vs_file_collisions(tmp_path: Path) -> None:
    # Direction 1: old has directory "extra", staged has regular file "extra".
    old1 = tmp_path / "old1"
    staged1 = tmp_path / "staged1"
    (old1 / "extra").mkdir(parents=True)
    staged1.mkdir()
    (staged1 / "extra").write_bytes(b"source-file")

    with pytest.raises(ValueError, match="Operator asset conflicts"):
        pub._preserve_additions(old1, staged1, managed={})

    # Direction 2: old has file "extra/custom.txt", staged has regular file "extra".
    old2 = tmp_path / "old2"
    staged2 = tmp_path / "staged2"
    (old2 / "extra").mkdir(parents=True)
    (old2 / "extra" / "custom.txt").write_bytes(b"custom")
    staged2.mkdir()
    (staged2 / "extra").write_bytes(b"source-file")

    with pytest.raises(ValueError, match="Operator asset conflicts"):
        pub._preserve_additions(old2, staged2, managed={"extra"})


# --- PR #4659: config_admin comma delimiter and underscore/plural credential options ---


@pytest.mark.parametrize(
    "value",
    [
        "HOST=db,pass=hunter2",
        "HOST=db,pw=hunter2",
        "HOST=db,passphrase=secret",
        "HOST=db,credentials=abc",
        "HOST=db,aws_signature=sig123",
        "HOST=db,client_credential=cred123",
        "HOST=db,service_credentials=cred123",
        "HOST=db,service-credentials=cred123",
    ],
)
def test_config_admin_redacts_comma_and_underscore_credential_options(value: str) -> None:
    assert config_admin._contains_credentials(value) is True
    rendered = config_admin._display_value("sandbox.runner_env", value, "config")
    assert rendered.redacted is True
    assert rendered.value == config_admin._REDACTED_VALUE


def test_config_admin_preserves_non_credential_comma_options() -> None:
    safe = "HOST=localhost,PORT=5432,max_tokens=1024,timeout=30"
    assert config_admin._contains_credentials(safe) is False
    rendered = config_admin._display_value("sandbox.runner_env", safe, "config")
    assert rendered.redacted is False
    assert rendered.value == safe


# --- PR #4655: install_manager private_index honors PIP_*/UV_* index env vars ---


@pytest.mark.parametrize("env_var", installer._SECRET_INDEX_ENV_VARS)
def test_install_manager_suppresses_output_when_private_index_env_set(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
) -> None:
    for var in installer._SECRET_INDEX_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(env_var, "https://user:supersecret@private.example/simple")

    def fake_run(cmd, *, check, stdout, stderr, text, timeout):
        stderr.write(b"Looking in indexes: https://user:supersecret@private.example/simple\n")
        stderr.flush()
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(installer.SetupSubprocessError) as exc_info:
        installer._run_subprocess(["pip", "install", "demo"])

    assert "supersecret" not in str(exc_info.value)
    assert str(exc_info.value) == "Command failed with exit code 1"


# --- PR #4652: FileLock fail-fast on permanent os.open errors + setup 503 mapping ---


@pytest.mark.parametrize(
    "err",
    [
        PermissionError(errno.EACCES, "Permission denied"),
        OSError(errno.EROFS, "Read-only file system"),
    ],
)
def test_file_lock_fails_fast_on_permanent_open_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    err: OSError,
) -> None:
    calls = 0

    def failing_open(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise err

    monkeypatch.setattr(os, "open", failing_open)
    lock = FileLock(tmp_path / "state.guard", timeout=10.0)
    t0 = time.monotonic()
    with pytest.raises(OSError):
        lock.acquire()
    elapsed = time.monotonic() - t0
    assert calls == 1
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_run_first_run_store_call_maps_timeout_lock_and_recovery_oserror_to_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. TimeoutError maps to 503.
    with pytest.raises(HTTPException) as exc_info:
        await setup_ep._run_first_run_store_call(lambda _store: (_ for _ in ()).throw(TimeoutError("lock timeout")))
    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "first_run_state_unavailable"

    # 2. Recovery quarantine write OSError inside FirstRunStateStore.load() maps to 503.
    state_path = tmp_path / "first_run_state.json"
    state_path.write_text("{corrupt-json", encoding="utf-8")
    monkeypatch.setattr(setup_ep, "FIRST_RUN_STATE_PATH", state_path)

    from tldw_Server_API.app.core.Setup.first_run_state import FirstRunStateStore

    def failing_atomic_write(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "cannot write quarantine")

    monkeypatch.setattr(FirstRunStateStore, "_atomic_write", staticmethod(failing_atomic_write))
    with pytest.raises(HTTPException) as exc_info:
        await setup_ep._run_first_run_store_call(lambda store: store.load())
    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "first_run_state_unavailable"

    # 3. Lock open OSError inside FirstRunStateStore.load() maps to 503.
    def failing_acquire(self):
        raise OSError(errno.EROFS, "read-only filesystem")

    monkeypatch.setattr(FileLock, "acquire", failing_acquire)
    with pytest.raises(HTTPException) as exc_info:
        await setup_ep._run_first_run_store_call(lambda store: store.load())
    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "first_run_state_unavailable"
