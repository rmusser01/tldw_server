"""AuthNZ and owner transport regressions; no agent or external provider."""

import asyncio
import json
import os
import secrets
import socket
import stat
import subprocess  # nosec B404
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from jose import jwt

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerTransport


def _file_snapshot(path: Path) -> tuple[bool, int | None, int | None, bytes | None]:
    if not path.exists():
        return (False, None, None, None)
    info = path.lstat()
    return (True, info.st_mtime_ns, info.st_size, path.read_bytes())


@pytest.mark.asyncio
async def test_real_authnz_api_attaches_to_the_existing_worker_session(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import api_probe

    dispatched = []

    async def current_owner(user_id, command):
        return user_id == probe.owner_user_id and command.session_id == "jobs-child"

    async def dispatch(command):
        dispatched.append(command.method)
        return {"session_id": command.session_id, "worker_pid": os.getpid(), "params": command.params}

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        assert probe.owner_user_id == 1  # Owner of the Stage 1 synthetic Jobs receipt.
        lookup = await probe.request("lookup", operation_id="attach-receipt")
        prompt = await probe.request("prompt", operation_id="prompt-receipt", params={"text": "synthetic"})

    assert lookup == {"session_id": "jobs-child", "worker_pid": os.getpid(), "params": {}}
    assert prompt["params"] == {"text": "synthetic"}
    assert probe.api_pid != os.getpid()
    assert dispatched == ["lookup", "prompt"]
    assert not probe.owner_socket.exists()
    assert not probe.api_socket.exists()


@pytest.mark.asyncio
async def test_api_rejects_wrong_user_bad_access_tokens_and_create_before_worker(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    checked = []

    async def current_owner(user_id, command):
        checked.append(user_id)
        return True

    async def dispatch(command):
        pytest.fail("API denial reached dispatch")

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        revoked = probe.issue_access()
        await probe.revoke_access(revoked)
        forged = jwt.encode(jwt.get_unverified_claims(probe.issue_access()), secrets.token_hex(32), algorithm="HS256")
        for token, expected_status, expected_code in (
            (probe.issue_access(other_user=True), 403, "inaccessible_owner"),
            (revoked, 401, "authentication_required"),
            (forged, 401, "authentication_required"),
            (probe.issue_access(expires_delta=timedelta(seconds=-60)), 401, "authentication_required"),
            (str(probe.owner_user_id), 401, "authentication_required"),
        ):
            with pytest.raises(ProbeRequestError) as rejected:
                await probe.request("lookup", operation_id="attach-receipt", access_token=token)
            assert rejected.value.status_code == expected_status
            assert rejected.value.code == expected_code

        with pytest.raises(ProbeRequestError, match="unsupported_owner_command") as unsupported:
            await probe.request("create", operation_id="never-create")
        assert unsupported.value.status_code == 400
        with pytest.raises(ProbeRequestError, match="stale_owner_epoch") as stale:
            await probe.request("lookup", operation_id="attach-receipt", epoch=2)
        assert stale.value.status_code == 409

    assert checked == []


@pytest.mark.asyncio
async def test_worker_checks_delegation_scope_expiry_and_current_access_before_dispatch(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, _fingerprint, api_probe

    dispatched = []
    allowed = True

    async def current_owner(user_id, command):
        return allowed and user_id == probe.owner_user_id

    async def dispatch(command):
        dispatched.append(command)
        return {"attached": True}

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        access = probe.issue_access()
        await probe.request("lookup", operation_id="attach-receipt", access_token=access)
        (original,) = dispatched
        claims = jwt.get_unverified_claims(original.delegation)
        transport = OwnerTransport(probe.owner_socket)

        for changes in (
            {"owner_id": "other-worker"},
            {"session_id": "other-session"},
            {"generation": 2},
            {"epoch": 2},
            {"operation_id": "other-receipt"},
            {"method": "prompt"},
            {"params": {"different": True}},
            {"delegation": access},
            {"delegation": jwt.encode(claims, secrets.token_hex(32), algorithm="HS256")},
            {"delegation": jwt.encode({**claims, "aud": "other-worker"}, probe._delegation_key, algorithm="HS256")},
            {
                "delegation": jwt.encode(
                    {**claims, "exp": int(time.time()) - 1}, probe._delegation_key, algorithm="HS256"
                )
            },
        ):
            with pytest.raises(LinkedACPError, match="inaccessible_owner"):
                await transport.request(original.model_copy(update=changes))

        for changes, code in (
            ({"epoch": 2}, "stale_owner_epoch"),
            ({"session_id": "other-session"}, "inaccessible_owner"),
            ({"method": "create"}, "unsupported_owner_command"),
        ):
            out_of_scope = original.model_copy(update=changes)
            signed = jwt.encode(
                {**claims, "command": _fingerprint(out_of_scope)}, probe._delegation_key, algorithm="HS256"
            )
            with pytest.raises(LinkedACPError, match=code):
                await transport.request(out_of_scope.model_copy(update={"delegation": signed}))

        # A fresh API credential cannot bypass the worker's current resource policy.
        allowed = False
        with pytest.raises(ProbeRequestError, match="inaccessible_owner"):
            await probe.request("lookup", operation_id="attach-receipt")
        allowed = True

        # Revocation after delegation, not just revocation before API admission.
        await probe.revoke_access(access)
        with pytest.raises(LinkedACPError, match="inaccessible_owner"):
            await transport.request(original)

    assert len(dispatched) == 1


def test_proof_startup_outside_pytest_pins_authnz_without_touching_checkout(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import (
        build_proof_authnz_env,
        generate_ephemeral_session_key,
        prepare_proof_authnz_files,
    )

    repo_root = Path(__file__).resolve().parents[4]
    checkout_files = (
        repo_root / "tldw_Server_API" / "Config_Files" / "config.txt",
        repo_root / "tldw_Server_API" / "Config_Files" / ".env",
        repo_root / "tldw_Server_API" / "Config_Files" / "session_encryption.key",
        repo_root / "Config_Files" / "session_encryption.key",
    )
    before = {path: _file_snapshot(path) for path in checkout_files}

    worker_root = tmp_path / "worker-env"
    worker_root.mkdir(mode=0o700)
    prepare_proof_authnz_files(worker_root)
    assert stat.S_IMODE((worker_root / "config.txt").lstat().st_mode) == 0o600
    assert stat.S_IMODE((worker_root / "empty.env").lstat().st_mode) == 0o600
    assert stat.S_IMODE((worker_root / "data").lstat().st_mode) == 0o700
    assert len(generate_ephemeral_session_key()) == 44

    api_child_env = build_proof_authnz_env(worker_root, database_url=f"sqlite:///{worker_root / 'x.db'}")
    assert "JWT_SECRET_KEY" not in api_child_env
    assert "SESSION_ENCRYPTION_KEY" not in api_child_env
    assert api_child_env["TLDW_ENV_FILE_EXCLUSIVE"] == "1"
    assert api_child_env["PYTHON_DOTENV_DISABLED"] == "1"
    assert api_child_env["AUTH_MODE"] == "multi_user"

    probe_root = tmp_path / "probe-root"
    probe_root.mkdir(mode=0o700)
    script = """
import asyncio
import os
import secrets
import sys
from pathlib import Path

from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import (
    ProbeRequestError,
    api_probe,
    build_proof_authnz_env,
    generate_ephemeral_session_key,
    prepare_proof_authnz_files,
)

assert "PYTEST_CURRENT_TEST" not in os.environ
assert "tldw_Server_API.app" not in sys.modules
assert not any(
    name.startswith("tldw_Server_API.app.core.AuthNZ") or name.endswith(".Users_DB")
    for name in sys.modules
)

worker_root = Path(sys.argv[1])
probe_root = Path(sys.argv[2])
prepare_proof_authnz_files(worker_root)
pinned = build_proof_authnz_env(
    worker_root,
    database_url=f"sqlite:///{worker_root / 'worker.db'}",
    jwt_secret_key=secrets.token_hex(32),
    session_encryption_key=generate_ephemeral_session_key(),
)
os.environ.clear()
os.environ.update(pinned)

async def main() -> None:
    dispatched = []

    async def current_owner(user_id: int, command) -> bool:
        return user_id == probe.owner_user_id and command.session_id == "outside-pytest"

    async def dispatch(command) -> dict[str, object]:
        dispatched.append(command.method)
        return {"ok": True, "method": command.method}

    async with api_probe(probe_root, "outside-pytest", dispatch=dispatch, current_owner=current_owner) as probe:
        assert await probe.request("lookup", operation_id="op-1") == {"ok": True, "method": "lookup"}
        try:
            await probe.request("prompt", operation_id="op-wrong", access_token=probe.issue_access(other_user=True))
        except ProbeRequestError as exc:
            assert exc.status_code == 403
            assert exc.code == "inaccessible_owner"
        else:
            raise AssertionError("expected ProbeRequestError for other_user")
    assert dispatched == ["lookup"]
    assert not probe.owner_socket.exists()
    assert not probe.api_socket.exists()

asyncio.run(main())
"""
    clean_env = {"PATH": os.defpath, "PYTHONPATH": str(repo_root), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(  # nosec B603
        [sys.executable, "-B", "-c", script, str(worker_root), str(probe_root)],
        cwd=worker_root,
        env=clean_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"

    after = {path: _file_snapshot(path) for path in checkout_files}
    assert after == before


@pytest.mark.asyncio
async def test_api_process_uses_ephemeral_session_key_and_never_touches_checkout_key(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import (
        api_probe,
        build_proof_authnz_env,
        generate_ephemeral_session_key,
        prepare_proof_authnz_files,
    )

    repo_root = Path(__file__).resolve().parents[4]
    checkout_key = repo_root / "tldw_Server_API" / "Config_Files" / "session_encryption.key"
    legacy_key = repo_root / "Config_Files" / "session_encryption.key"
    before_checkout = _file_snapshot(checkout_key)
    before_legacy = _file_snapshot(legacy_key)

    async def current_owner(user_id, command):
        return True

    async def dispatch(command):
        return {"ok": True}

    async with api_probe(tmp_path, "ephemeral-key", dispatch=dispatch, current_owner=current_owner) as probe:
        assert await probe.request("lookup", operation_id="ephemeral-1") == {"ok": True}

    assert _file_snapshot(checkout_key) == before_checkout
    assert _file_snapshot(legacy_key) == before_legacy

    # Exercise acp_proof_auth.__main__ in a clean subprocess and verify SessionManager
    # received the ephemeral bootstrap key rather than reading from disk.
    sub_root = tmp_path / "main-sub"
    sub_root.mkdir(mode=0o700)
    prepare_proof_authnz_files(sub_root)
    db_url = f"sqlite:///{sub_root / 'users.db'}"
    env = build_proof_authnz_env(sub_root, database_url=db_url)
    auth_key = secrets.token_hex(32)
    session_key = generate_ephemeral_session_key()

    seed_driver = """
import asyncio
import json
import sys
from pathlib import Path

sub_root = Path(sys.argv[1])
db_url = sys.argv[2]
auth_key = sys.argv[3]

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

async def seed() -> None:
    settings = Settings.model_construct(
        AUTH_MODE="multi_user",
        DATABASE_URL=db_url,
        JWT_SECRET_KEY=auth_key,
        JWT_ALGORITHM="HS256",
        JWT_ISSUER="task13379-proof-api",
        JWT_AUDIENCE="task13379-proof-access",
        PII_REDACT_LOGS=True,
    )
    pool = DatabasePool(settings)
    await pool.initialize()
    try:
        users = UsersDB(pool)
        await users.initialize(ensure_schema=False)
        user = await users.create_user("probe-owner", "probe-owner@example.invalid", "!", is_verified=True)
        await AuthnzTokenBlacklistRepo(pool).ensure_schema()
        token = JWTService(settings).create_access_token(int(user["id"]), "probe-owner", "user")
        (sub_root / "seed.json").write_text(
            json.dumps({"owner_id": int(user["id"]), "access_token": token}),
            encoding="ascii",
        )
    finally:
        await pool.close()

asyncio.run(seed())
"""
    seed_res = subprocess.run(  # nosec B603
        [sys.executable, "-B", "-c", seed_driver, str(sub_root), db_url, auth_key],
        cwd=sub_root,
        env=build_proof_authnz_env(
            sub_root,
            database_url=db_url,
            jwt_secret_key=auth_key,
            session_encryption_key=generate_ephemeral_session_key(),
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert seed_res.returncode == 0, f"stdout={seed_res.stdout}\nstderr={seed_res.stderr}"
    seed_data = json.loads((sub_root / "seed.json").read_text(encoding="ascii"))

    main_driver = """
import io
import json
import os
import runpy
import secrets
import sys
import tempfile
from pathlib import Path

import httpx
import uvicorn
from cryptography.fernet import Fernet

assert "JWT_SECRET_KEY" not in os.environ
assert "SESSION_ENCRYPTION_KEY" not in os.environ

auth_key = sys.argv[1]
session_key = sys.argv[2]
owner_id = int(sys.argv[3])
access_token = sys.argv[4]

bootstrap = {
    "auth_key": auth_key,
    "session_encryption_key": session_key,
    "delegation_key": secrets.token_hex(32),
    "scope": {"owner_id": "proof-worker", "session_id": "s1", "generation": 1, "epoch": 1},
    "owner_user_id": owner_id,
}
captured = {}

class _FakeServer:
    def __init__(self, config):
        self.config = config

    async def serve(self, sockets=None):
        assert sockets and len(sockets) == 1
        app = self.config.app
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post(
                "/probe/command",
                headers={"Authorization": f"Bearer {access_token}"},
                json={"session_id": "s1", "generation": 1, "epoch": 1, "operation_id": "op1", "method": "lookup", "params": {}},
            )
            # Owner socket does not exist, so owner transport returns 403 inaccessible_owner AFTER AuthNZ + SessionManager ran.
            captured["status"] = resp.status_code
        from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
        mgr = await get_session_manager()
        captured["persisted_key_path"] = mgr._persisted_key_path
        captured["settings_key"] = mgr.settings.SESSION_ENCRYPTION_KEY
        token = mgr.cipher_suite.encrypt(b"ephemeral-check")
        assert Fernet(session_key.encode("ascii")).decrypt(token) == b"ephemeral-check"

sock_dir = Path(tempfile.mkdtemp(prefix="acpa-main-", dir=Path(os.path.realpath("/tmp"))))
try:
    api_sock = sock_dir / "api"
    owner_sock = sock_dir / "owner"
    uvicorn.Server = _FakeServer
    sys.argv = ["acp_proof_auth", str(api_sock), str(owner_sock)]
    sys.stdin = io.StringIO(json.dumps(bootstrap))
    runpy.run_module("tldw_Server_API.tests.Chat_Macros.acp_proof_auth", run_name="__main__")
finally:
    for child in sock_dir.iterdir():
        child.unlink(missing_ok=True)
    sock_dir.rmdir()
assert captured["status"] == 403
assert captured["persisted_key_path"] is None
assert captured["settings_key"] == session_key
assert os.environ["JWT_SECRET_KEY"] == auth_key
assert os.environ["SESSION_ENCRYPTION_KEY"] == session_key
"""
    res = subprocess.run(  # nosec B603
        [
            sys.executable,
            "-B",
            "-c",
            main_driver,
            auth_key,
            session_key,
            str(seed_data["owner_id"]),
            seed_data["access_token"],
        ],
        cwd=sub_root,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert _file_snapshot(checkout_key) == before_checkout
    assert _file_snapshot(legacy_key) == before_legacy

    # Missing or empty session_encryption_key / auth_key in __main__ must fail closed.
    bad_driver = """
import io
import os
import runpy
import sys
import tempfile
from pathlib import Path
import uvicorn

class _NoopServer:
    def __init__(self, config):
        pass
    async def serve(self, sockets=None):
        return None

uvicorn.Server = _NoopServer
sock_dir = Path(tempfile.mkdtemp(prefix="acpa-bad-", dir=Path(os.path.realpath("/tmp"))))
try:
    sys.argv = ["acp_proof_auth", str(sock_dir / "api"), str(sock_dir / "owner")]
    sys.stdin = io.StringIO(os.environ["BAD_BOOTSTRAP"])
    runpy.run_module("tldw_Server_API.tests.Chat_Macros.acp_proof_auth", run_name="__main__")
finally:
    for child in sock_dir.iterdir():
        child.unlink(missing_ok=True)
    sock_dir.rmdir()
"""
    for bad_payload in (
        {"auth_key": auth_key},
        {"auth_key": auth_key, "session_encryption_key": ""},
        {"session_encryption_key": session_key},
        {"auth_key": "", "session_encryption_key": session_key},
    ):
        bad = subprocess.run(  # nosec B603
            [sys.executable, "-B", "-c", bad_driver],
            cwd=sub_root,
            env={**env, "BAD_BOOTSTRAP": json.dumps(bad_payload)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert bad.returncode != 0, f"expected failure for {bad_payload}"


@pytest.mark.asyncio
async def test_account_deactivation_denies_api_ingress_and_existing_delegation(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    dispatched = []

    async def current_owner(user_id, command):
        return user_id == probe.owner_user_id

    async def dispatch(command):
        dispatched.append(command)
        return {"ok": True}

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        access = probe.issue_access()
        assert await probe.request("lookup", operation_id="active-1", access_token=access) == {"ok": True}
        (original,) = dispatched
        transport = OwnerTransport(probe.owner_socket)

        await probe.set_user_active(active=False)
        for token in (access, probe.issue_access()):
            with pytest.raises(ProbeRequestError) as rejected:
                await probe.request("lookup", operation_id="inactive-api", access_token=token)
            assert rejected.value.status_code == 403
            assert rejected.value.code == "inaccessible_owner"

        with pytest.raises(LinkedACPError, match="inaccessible_owner"):
            await transport.request(original)

        await probe.set_user_active(active=True)
        assert await probe.request("lookup", operation_id="restored-1") == {"ok": True}

    assert len(dispatched) == 2


@pytest.mark.asyncio
async def test_security_lock_denies_api_ingress_with_423_and_existing_delegation(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    dispatched = []

    async def current_owner(user_id, command):
        return user_id == probe.owner_user_id

    async def dispatch(command):
        dispatched.append(command)
        return {"ok": True}

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        access = probe.issue_access()
        assert await probe.request("lookup", operation_id="unlocked-1", access_token=access) == {"ok": True}
        (original,) = dispatched
        transport = OwnerTransport(probe.owner_socket)

        await probe.set_security_lock(locked=True)
        with pytest.raises(ProbeRequestError) as locked:
            await probe.request("lookup", operation_id="locked-api", access_token=access)
        assert locked.value.status_code == 423
        assert locked.value.code == "account_locked"
        assert "This account is locked" not in str(locked.value)

        with pytest.raises(LinkedACPError, match="inaccessible_owner"):
            await transport.request(original)

        await probe.set_security_lock(locked=False)
        assert await probe.request("lookup", operation_id="unlocked-2", access_token=access) == {"ok": True}

    assert len(dispatched) == 2


@pytest.mark.asyncio
async def test_credentials_valid_after_denies_stale_access_and_delegation_while_fresh_works(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    dispatched = []

    async def current_owner(user_id, command):
        return user_id == probe.owner_user_id

    async def dispatch(command):
        dispatched.append(command)
        return {"ok": True}

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        stale_access = probe.issue_access()
        stale_iat = int(jwt.get_unverified_claims(stale_access)["iat"])
        assert await probe.request("lookup", operation_id="pre-reset", access_token=stale_access) == {"ok": True}
        (original,) = dispatched
        transport = OwnerTransport(probe.owner_socket)

        # Future valid_after blocks both API ingress (401) and already-minted delegation.
        await probe.set_credentials_valid_after(datetime.now(timezone.utc) + timedelta(seconds=60))
        with pytest.raises(ProbeRequestError) as rejected:
            await probe.request("lookup", operation_id="future-api", access_token=stale_access)
        assert rejected.value.status_code == 401
        assert rejected.value.code == "authentication_required"

        with pytest.raises(LinkedACPError, match="inaccessible_owner"):
            await transport.request(original)

        # Advancing valid_after just past stale_iat keeps stale_access/original denied while fresh_access succeeds.
        while int(time.time()) <= stale_iat:
            await asyncio.sleep(0.1)
        await probe.set_credentials_valid_after(datetime.fromtimestamp(stale_iat + 1, timezone.utc))
        with pytest.raises(ProbeRequestError) as still_stale:
            await probe.request("lookup", operation_id="stale-api", access_token=stale_access)
        assert still_stale.value.status_code == 401
        with pytest.raises(LinkedACPError, match="inaccessible_owner"):
            await transport.request(original)

        fresh_access = probe.issue_access()
        assert await probe.request("lookup", operation_id="fresh-after-advance", access_token=fresh_access) == {
            "ok": True
        }

        # Clearing valid_after also allows freshly minted tokens.
        await probe.set_credentials_valid_after(None)
        assert await probe.request("lookup", operation_id="fresh-after-clear", access_token=probe.issue_access()) == {
            "ok": True
        }

    assert len(dispatched) == 3


@pytest.mark.asyncio
async def test_api_probe_enforces_shared_deadline_and_fences_before_dispatch(tmp_path, monkeypatch):
    from tldw_Server_API.tests.Chat_Macros import acp_proof_auth
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    loop = asyncio.get_running_loop()

    async def never_owner(user_id, command):
        pytest.fail("expired deadline should fail before starting OwnerServer")

    async def never_dispatch(command):
        pytest.fail("expired deadline should fail before dispatch")

    with pytest.raises(TimeoutError):
        async with api_probe(
            tmp_path,
            "expired-before-start",
            dispatch=never_dispatch,
            current_owner=never_owner,
            deadline=loop.time() - 0.1,
        ):
            pass

    dispatched = []
    owner_checks = []
    delay_until_expired = False
    offset = [0.0]
    monkeypatch.setattr(acp_proof_auth, "_loop_now", lambda lp: lp.time() + offset[0])
    deadline = loop.time() + 60.0

    async def current_owner(user_id, command):
        owner_checks.append(command.operation_id)
        if delay_until_expired:
            offset[0] += 61.0
        return True

    async def dispatch(command):
        dispatched.append(command.operation_id)
        return {"ok": True}

    async with api_probe(
        tmp_path,
        "shared-deadline",
        dispatch=dispatch,
        current_owner=current_owner,
        deadline=deadline,
    ) as probe:
        assert await probe.request("lookup", operation_id="before-deadline") == {"ok": True}

        delay_until_expired = True
        with pytest.raises(ProbeRequestError) as post_check_expired:
            await probe.request("lookup", operation_id="expires-in-current-owner")
        assert post_check_expired.value.status_code == 503
        assert post_check_expired.value.code == "owner_timeout"

        with pytest.raises(ProbeRequestError) as pre_check_expired:
            await probe.request("lookup", operation_id="after-deadline")
        assert pre_check_expired.value.status_code == 503
        assert pre_check_expired.value.code == "owner_timeout"

    assert dispatched == ["before-deadline"]
    assert owner_checks == ["before-deadline", "expires-in-current-owner"]


@pytest.mark.asyncio
async def test_teardown_fences_and_closes_owner_before_stopping_api_process(tmp_path, monkeypatch):
    from tldw_Server_API.tests.Chat_Macros import acp_proof_auth
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    dispatched = []
    teardown_observations = []
    probe_ref = None
    captured_command = None
    orig_stop = acp_proof_auth._stop_api_process

    async def wrapped_stop(process):
        assert probe_ref is not None and captured_command is not None
        assert process.returncode is None
        assert not probe_ref.owner_socket.exists()
        owner_closed = False
        try:
            await OwnerTransport(probe_ref.owner_socket).request(captured_command)
        except LinkedACPError as exc:
            assert exc.code == "inaccessible_owner"
            owner_closed = True
        api_denied = False
        try:
            await probe_ref.request("lookup", operation_id="during-teardown")
        except ProbeRequestError as exc:
            assert exc.status_code == 403
            assert exc.code == "inaccessible_owner"
            api_denied = True
        teardown_observations.append((owner_closed, api_denied))
        await orig_stop(process)

    monkeypatch.setattr(acp_proof_auth, "_stop_api_process", wrapped_stop)

    async def current_owner(user_id, command):
        return user_id == probe_ref.owner_user_id

    async def dispatch(command):
        dispatched.append(command)
        return {"ok": True}

    async with api_probe(tmp_path, "teardown-order", dispatch=dispatch, current_owner=current_owner) as probe:
        probe_ref = probe
        assert await probe.request("lookup", operation_id="initial") == {"ok": True}
        (captured_command,) = dispatched

    assert teardown_observations == [(True, True)]
    assert len(dispatched) == 1
    assert not probe_ref.owner_socket.exists()
    assert not probe_ref.api_socket.exists()


@pytest.mark.asyncio
async def test_live_owner_loss_denies_lookup_and_prompt_while_api_alive(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    dispatched = []

    async def current_owner(user_id, command):
        return user_id == probe.owner_user_id

    async def dispatch(command):
        dispatched.append(command.method)
        return {"ok": True}

    async with api_probe(tmp_path, "owner-loss", dispatch=dispatch, current_owner=current_owner) as probe:
        assert await probe.request("lookup", operation_id="before-loss") == {"ok": True}
        await probe.close_owner()

        assert not probe.owner_socket.exists()
        assert probe.api_socket.exists()
        os.kill(probe.api_pid, 0)

        for method, op_id in (("lookup", "lost-lookup"), ("prompt", "lost-prompt")):
            with pytest.raises(ProbeRequestError) as lost:
                await probe.request(method, operation_id=op_id, params={"text": "nope"})
            assert lost.value.status_code == 403
            assert lost.value.code == "inaccessible_owner"

    assert dispatched == ["lookup"]


@pytest.mark.asyncio
async def test_socket_receipt_records_private_dir_and_recovers_orphaned_sockets(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import api_probe, cleanup_recorded_sockets

    tmp_real = Path(os.path.realpath("/tmp"))  # nosec B108
    receipt_path = tmp_path / "socket-receipt.json"

    async def current_owner(user_id, command):
        return True

    async def dispatch(command):
        return {"ok": True}

    async with api_probe(
        tmp_path,
        "socket-receipt",
        dispatch=dispatch,
        current_owner=current_owner,
        socket_receipt_path=receipt_path,
    ) as probe:
        assert receipt_path.is_file()
        assert not receipt_path.is_symlink()
        assert stat.S_IMODE(receipt_path.lstat().st_mode) == 0o600
        socket_dir = probe.owner_socket.parent
        assert socket_dir.parent == tmp_real
        assert socket_dir.name.startswith("acpa-")
        assert stat.S_IMODE(socket_dir.lstat().st_mode) == 0o700
        assert json.loads(receipt_path.read_text(encoding="ascii")) == {
            "socket_dir": str(socket_dir),
            "sockets": ["api", "owner"],
        }

    assert not socket_dir.exists()
    assert cleanup_recorded_sockets(receipt_path) is True

    # Simulate an orphaned private socket directory with bound api + owner Unix sockets.
    orphan_dir = Path(tempfile.mkdtemp(prefix="acpa-", dir=tmp_real))
    try:
        for sock_name in ("api", "owner"):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.bind(str(orphan_dir / sock_name))
                (orphan_dir / sock_name).chmod(0o600)
        orphan_receipt = tmp_path / "orphan-receipt.json"
        orphan_receipt.write_text(
            json.dumps({"socket_dir": str(orphan_dir), "sockets": ["api", "owner"]}),
            encoding="ascii",
        )
        assert cleanup_recorded_sockets(orphan_receipt) is True
        assert not orphan_dir.exists()
        assert cleanup_recorded_sockets(orphan_receipt) is True
    finally:
        if orphan_dir.exists():
            for child in orphan_dir.iterdir():
                child.unlink(missing_ok=True)
            orphan_dir.rmdir()

    # Tampered receipts and directories must fail closed without deleting.
    bad_dir = Path(tempfile.mkdtemp(prefix="acpa-", dir=tmp_real))
    wrong_prefix_dir = Path(tempfile.mkdtemp(prefix="other-", dir=tmp_real))
    outside_dir = tmp_path / "acpa-outside"
    outside_dir.mkdir(mode=0o700)
    try:
        for sock_name in ("api", "owner"):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.bind(str(bad_dir / sock_name))
        (bad_dir / "extra").write_text("keep", encoding="ascii")

        # 1) Extra unexpected entry inside directory -> refuses without deleting anything.
        extra_receipt = tmp_path / "extra-receipt.json"
        extra_receipt.write_text(
            json.dumps({"socket_dir": str(bad_dir), "sockets": ["api", "owner"]}), encoding="ascii"
        )
        with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
            cleanup_recorded_sockets(extra_receipt)
        assert (bad_dir / "api").exists()
        assert (bad_dir / "owner").exists()
        assert (bad_dir / "extra").exists()
        (bad_dir / "extra").unlink()

        # 2) Insecure 0o755 directory permissions -> refuses without deleting.
        bad_dir.chmod(0o755)
        with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
            cleanup_recorded_sockets(extra_receipt)
        assert bad_dir.exists() and (bad_dir / "api").exists()
        bad_dir.chmod(0o700)

        # 3) Receipt path is a symlink -> refuses without deleting.
        symlink_receipt = tmp_path / "symlink-receipt.json"
        symlink_receipt.symlink_to(extra_receipt)
        with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
            cleanup_recorded_sockets(symlink_receipt)
        assert bad_dir.exists()

        # 4) socket_dir in receipt is a symlink -> refuses without deleting.
        symlink_dir = Path(tempfile.mkdtemp(prefix="acpa-", dir=tmp_real))
        symlink_dir.rmdir()
        symlink_dir.symlink_to(bad_dir)
        try:
            dir_link_receipt = tmp_path / "dir-link-receipt.json"
            dir_link_receipt.write_text(
                json.dumps({"socket_dir": str(symlink_dir), "sockets": ["api", "owner"]}),
                encoding="ascii",
            )
            with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
                cleanup_recorded_sockets(dir_link_receipt)
            assert bad_dir.exists() and (bad_dir / "api").exists()
        finally:
            symlink_dir.unlink(missing_ok=True)

        # 5) Wrong parent outside /tmp, dotdot traversal, wrong prefix, wrong sockets list.
        (outside_dir / "api").touch()
        for bad_json in (
            {"socket_dir": str(outside_dir), "sockets": ["api", "owner"]},
            {"socket_dir": f"{tmp_real}/acpa-a/../{bad_dir.name}", "sockets": ["api", "owner"]},
            {"socket_dir": str(wrong_prefix_dir), "sockets": ["api", "owner"]},
            {"socket_dir": str(bad_dir), "sockets": ["api", "extra"]},
        ):
            tampered = tmp_path / "tampered.json"
            tampered.write_text(json.dumps(bad_json), encoding="ascii")
            with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
                cleanup_recorded_sockets(tampered)
        assert outside_dir.exists() and (outside_dir / "api").exists()
        assert wrong_prefix_dir.exists()
        assert bad_dir.exists()

        # 6) Symlink entry inside socket_dir -> refuses without deleting.
        (bad_dir / "api").unlink()
        (bad_dir / "api").symlink_to(outside_dir / "api")
        with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
            cleanup_recorded_sockets(extra_receipt)
        assert bad_dir.exists() and (bad_dir / "owner").exists()

        # 7) Writing receipt refuses a symlink target at socket_receipt_path.
        target_symlink = tmp_path / "target-symlink.json"
        target_symlink.symlink_to(tmp_path / "other.json")
        with pytest.raises(RuntimeError):
            async with api_probe(
                tmp_path,
                "symlink-receipt-target",
                dispatch=dispatch,
                current_owner=current_owner,
                socket_receipt_path=target_symlink,
            ):
                pass
    finally:
        if bad_dir.exists():
            for child in bad_dir.iterdir():
                child.unlink(missing_ok=True)
            bad_dir.rmdir()
        if wrong_prefix_dir.exists():
            wrong_prefix_dir.rmdir()


def test_write_socket_receipt_closes_fd_when_fchmod_or_fdopen_fails(tmp_path, monkeypatch):
    from tldw_Server_API.tests.Chat_Macros import acp_proof_auth

    opened_fds: list[int] = []
    closed_fds: list[int] = []
    temp_paths: list[Path] = []
    orig_mkstemp = acp_proof_auth.tempfile.mkstemp
    orig_close = acp_proof_auth.os.close

    def tracked_mkstemp(*args, **kwargs):
        fd, name = orig_mkstemp(*args, **kwargs)
        opened_fds.append(fd)
        temp_paths.append(Path(name))
        return fd, name

    def tracked_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    monkeypatch.setattr(acp_proof_auth.tempfile, "mkstemp", tracked_mkstemp)
    monkeypatch.setattr(acp_proof_auth.os, "close", tracked_close)

    try:

        def fail_fchmod(_fd: int, _mode: int) -> None:
            raise OSError("synthetic fchmod failure")

        with monkeypatch.context() as patch:
            patch.setattr(acp_proof_auth.os, "fchmod", fail_fchmod)
            with pytest.raises(OSError, match="synthetic fchmod failure"):
                acp_proof_auth._write_socket_receipt(tmp_path / "receipt.json", tmp_path / "acpa-sock")

        assert len(opened_fds) == 1
        assert opened_fds[0] in closed_fds
        assert not temp_paths[0].exists()

        def fail_fdopen(*_args, **_kwargs):
            raise OSError("synthetic fdopen failure")

        with monkeypatch.context() as patch:
            patch.setattr(acp_proof_auth.os, "fdopen", fail_fdopen)
            with pytest.raises(OSError, match="synthetic fdopen failure"):
                acp_proof_auth._write_socket_receipt(tmp_path / "receipt.json", tmp_path / "acpa-sock")

        assert len(opened_fds) == 2
        assert opened_fds[1] in closed_fds
        assert not temp_paths[1].exists()
    finally:
        for fd in opened_fds:
            if fd not in closed_fds:
                orig_close(fd)


def test_cleanup_recorded_sockets_closes_fd_on_validation_or_fstat_error(tmp_path, monkeypatch):
    from tldw_Server_API.tests.Chat_Macros import acp_proof_auth

    opened_fds: list[int] = []
    closed_fds: list[int] = []
    orig_open = acp_proof_auth.os.open
    orig_close = acp_proof_auth.os.close

    def tracked_open(*args, **kwargs):
        fd = orig_open(*args, **kwargs)
        opened_fds.append(fd)
        return fd

    def tracked_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    monkeypatch.setattr(acp_proof_auth.os, "open", tracked_open)
    monkeypatch.setattr(acp_proof_auth.os, "close", tracked_close)

    try:
        dir_receipt = tmp_path / "dir-receipt"
        dir_receipt.mkdir()
        with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
            acp_proof_auth.cleanup_recorded_sockets(dir_receipt)
        assert len(opened_fds) == 1
        assert opened_fds[0] in closed_fds

        file_receipt = tmp_path / "receipt.json"
        file_receipt.write_text("{}", encoding="ascii")

        def fail_fstat(_fd: int):
            raise OSError("synthetic fstat failure")

        with monkeypatch.context() as patch:
            patch.setattr(acp_proof_auth.os, "fstat", fail_fstat)
            with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
                acp_proof_auth.cleanup_recorded_sockets(file_receipt)
        assert len(opened_fds) == 2
        assert opened_fds[1] in closed_fds

        def fail_fdopen(*_args, **_kwargs):
            raise OSError("synthetic fdopen failure")

        with monkeypatch.context() as patch:
            patch.setattr(acp_proof_auth.os, "fdopen", fail_fdopen)
            with pytest.raises(RuntimeError, match="socket_cleanup_unverified"):
                acp_proof_auth.cleanup_recorded_sockets(file_receipt)
        assert len(opened_fds) == 3
        assert opened_fds[2] in closed_fds
    finally:
        for fd in opened_fds:
            if fd not in closed_fds:
                orig_close(fd)
