"""Test-only, same-host AuthNZ API ingress for an existing Jobs-owned session.

``api_probe(root, session_id, dispatch=..., current_owner=...)`` starts the
owner listener on the caller's event loop and a separate FastAPI process. The
controller supplies the already-running dispatch and an asynchronous resource
policy check ``(authnz_user_id, OwnerCommand) -> bool``. Call ``probe.request``
to exercise the API. No production route, runtime launch, or proof verdict.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import secrets
import socket
import stat
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from jose import JWTError, jwt
from pydantic import JsonValue, ValidationError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import (
        OwnerCommand,
        OwnerDispatcher,
    )
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo

CurrentOwner = Callable[[int, "OwnerCommand"], Awaitable[bool]]
_ALGORITHM = "HS256"
_ISSUER = "task13379-proof-api"
_ACCESS_AUDIENCE = "task13379-proof-access"
_ACCESS_KIND = "access"
_TTL = 15
_TIMEOUT = 30
_STARTUP_TIMEOUT = 20.0
_PATH = "/probe/command"
_MODULE = "tldw_Server_API.tests.Chat_Macros.acp_proof_auth"
_SOCKET_PREFIX = "acpa-"
_EXPECTED_SOCKET_NAMES = frozenset({"api", "owner"})


class ProbeRequestError(RuntimeError):
    """A sanitized API denial or transport failure; never holds request data."""

    def __init__(self, code: str, status_code: int) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


def _tmp_socket_root() -> Path:
    return Path(os.path.realpath("/tmp"))  # nosec B108


def prepare_proof_authnz_files(root: Path) -> None:
    """Create isolated empty config/env files and private data directory under ``root``."""
    root = Path(root)
    for filename in ("config.txt", "empty.env"):
        target = root / filename
        if target.is_symlink():
            raise RuntimeError("proof_config_symlink_refused")
        fd = os.open(target, os.O_CREAT | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
    data_dir = root / "data"
    if data_dir.is_symlink():
        raise RuntimeError("proof_data_dir_symlink_refused")
    data_dir.mkdir(mode=0o700, exist_ok=True)
    data_dir.chmod(0o700)


def generate_ephemeral_session_key() -> str:
    """Generate a fresh 32-byte urlsafe-base64 Fernet session encryption key."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")


def build_proof_authnz_env(
    root: Path,
    *,
    database_url: str,
    jwt_secret_key: str | None = None,
    session_encryption_key: str | None = None,
) -> dict[str, str]:
    """Return the canonical proof-only AuthNZ environment variables."""
    root = Path(root)
    env = {
        "PATH": os.defpath,
        "HOME": str(root),
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TLDW_CONFIG_FILE": str(root / "config.txt"),
        "TLDW_ENV_FILE": str(root / "empty.env"),
        "TLDW_ENV_FILE_EXCLUSIVE": "1",
        "PYTHON_DOTENV_DISABLED": "1",
        "USER_DB_BASE_DIR": str(root / "data"),
        "AUTH_MODE": "multi_user",
        "DATABASE_URL": database_url,
        "JWT_ALGORITHM": _ALGORITHM,
        "JWT_ISSUER": _ISSUER,
        "JWT_AUDIENCE": _ACCESS_AUDIENCE,
        "PII_REDACT_LOGS": "true",
        "REDIS_ENABLED": "false",
    }
    if jwt_secret_key:
        env["JWT_SECRET_KEY"] = jwt_secret_key
    if session_encryption_key:
        env["SESSION_ENCRYPTION_KEY"] = session_encryption_key
    return env


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_socket_receipt(receipt_path: Path, socket_dir: Path) -> None:
    receipt_path = Path(receipt_path)
    with suppress(FileNotFoundError):
        existing = receipt_path.lstat()
        if not stat.S_ISREG(existing.st_mode):
            raise RuntimeError("socket_receipt_invalid")
    parent_info = receipt_path.parent.lstat()
    if not stat.S_ISDIR(parent_info.st_mode):
        raise RuntimeError("socket_receipt_invalid")
    fd, tmp_name = tempfile.mkstemp(prefix=".socket-receipt-", dir=receipt_path.parent)
    try:
        try:
            os.fchmod(fd, 0o600)
            handle = os.fdopen(fd, "w", encoding="ascii")
        except BaseException:
            with suppress(OSError):
                os.close(fd)
            raise
        with handle:
            handle.write(
                json.dumps({"socket_dir": str(socket_dir), "sockets": ["api", "owner"]}, sort_keys=True) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        with suppress(FileNotFoundError):
            existing = receipt_path.lstat()
            if not stat.S_ISREG(existing.st_mode):
                raise RuntimeError("socket_receipt_invalid")
        os.replace(tmp_name, receipt_path)
        _sync_directory(receipt_path.parent)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _validate_socket_dir_path(raw_dir: object) -> Path:
    if not isinstance(raw_dir, str) or not raw_dir or "\x00" in raw_dir:
        raise RuntimeError("socket_cleanup_unverified")
    normalized = os.path.normpath(raw_dir)
    socket_dir = Path(raw_dir)
    if raw_dir != normalized or str(socket_dir) != raw_dir or not socket_dir.is_absolute() or ".." in socket_dir.parts:
        raise RuntimeError("socket_cleanup_unverified")
    if (
        socket_dir.parent != _tmp_socket_root()
        or not socket_dir.name.startswith(_SOCKET_PREFIX)
        or len(socket_dir.name) <= len(_SOCKET_PREFIX)
    ):
        raise RuntimeError("socket_cleanup_unverified")
    return socket_dir


def _cleanup_socket_dir(socket_dir: Path, expected_names: frozenset[str] = _EXPECTED_SOCKET_NAMES) -> bool:
    """Validate and remove one private socket directory and its expected socket entries."""
    validated_dir = _validate_socket_dir_path(str(socket_dir))
    try:
        dir_info = validated_dir.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        raise RuntimeError("socket_cleanup_unverified") from None
    if not stat.S_ISDIR(dir_info.st_mode) or dir_info.st_uid != os.getuid() or stat.S_IMODE(dir_info.st_mode) != 0o700:
        raise RuntimeError("socket_cleanup_unverified")
    try:
        entries = list(validated_dir.iterdir())
    except OSError:
        raise RuntimeError("socket_cleanup_unverified") from None

    for entry in entries:
        if entry.name not in expected_names:
            raise RuntimeError("socket_cleanup_unverified")
        try:
            entry_info = entry.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            raise RuntimeError("socket_cleanup_unverified") from None
        if stat.S_ISLNK(entry_info.st_mode) or stat.S_ISDIR(entry_info.st_mode):
            raise RuntimeError("socket_cleanup_unverified")
        if not (stat.S_ISSOCK(entry_info.st_mode) or stat.S_ISREG(entry_info.st_mode)):
            raise RuntimeError("socket_cleanup_unverified")
        if entry_info.st_uid != os.getuid():
            raise RuntimeError("socket_cleanup_unverified")

    try:
        for entry in entries:
            entry.unlink(missing_ok=True)
        validated_dir.rmdir()
    except OSError:
        raise RuntimeError("socket_cleanup_unverified") from None

    try:
        validated_dir.lstat()
    except FileNotFoundError:
        return True
    raise RuntimeError("socket_cleanup_unverified")


def cleanup_recorded_sockets(receipt_path: Path) -> bool:
    """Verify a socket receipt JSON and safely remove the recorded private socket directory."""
    receipt_path = Path(receipt_path)
    try:
        fd = os.open(receipt_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        raise RuntimeError("socket_cleanup_unverified") from None
    try:
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                raise RuntimeError("socket_cleanup_unverified")
            handle = os.fdopen(fd, "r", encoding="utf-8")
        except BaseException:
            with suppress(OSError):
                os.close(fd)
            raise
        with handle:
            raw = handle.read(4097)
    except OSError:
        raise RuntimeError("socket_cleanup_unverified") from None
    except UnicodeError:
        raise RuntimeError("socket_cleanup_unverified") from None
    if len(raw) > 4096:
        raise RuntimeError("socket_cleanup_unverified")
    try:
        data = json.loads(raw)
    except ValueError:
        raise RuntimeError("socket_cleanup_unverified") from None
    if not isinstance(data, dict) or set(data.keys()) != {"socket_dir", "sockets"}:
        raise RuntimeError("socket_cleanup_unverified")
    sockets_list = data["sockets"]
    if not isinstance(sockets_list, list) or sockets_list != ["api", "owner"]:
        raise RuntimeError("socket_cleanup_unverified")
    if any(type(name) is not str for name in sockets_list):
        raise RuntimeError("socket_cleanup_unverified")
    socket_dir = _validate_socket_dir_path(data["socket_dir"])
    return _cleanup_socket_dir(socket_dir, frozenset(sockets_list))


def _fingerprint(command: OwnerCommand) -> str:
    raw = json.dumps(
        command.model_dump(exclude={"delegation"}), sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _audience(scope: dict[str, str | int]) -> str:
    return f"task13379-proof-owner:{scope['owner_id']}"


def _check_scope(command: OwnerCommand, scope: dict[str, str | int]) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

    if any(getattr(command, key) != value for key, value in scope.items() if key != "epoch"):
        raise LinkedACPError("inaccessible_owner")
    if command.epoch != scope["epoch"]:
        raise LinkedACPError("stale_owner_epoch")
    if command.method == "create":
        raise LinkedACPError("unsupported_owner_command")


def _loop_now(loop: asyncio.AbstractEventLoop) -> float:
    return loop.time()


def _remaining_deadline(deadline: float | None, loop: asyncio.AbstractEventLoop) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - _loop_now(loop)
    if remaining <= 0:
        raise TimeoutError
    return remaining


@dataclass(frozen=True)
class APIProbe:
    """Private endpoints and test credentials for one scoped worker session."""

    owner_user_id: int
    other_user_id: int
    api_pid: int
    api_socket: Path
    owner_socket: Path
    _scope: dict[str, str | int]
    _issuer: JWTService = field(repr=False)
    _blacklist: AuthnzTokenBlacklistRepo = field(repr=False)
    _delegation_key: str = field(repr=False)
    _pool: DatabasePool = field(repr=False)
    _close_owner: Callable[[], Awaitable[None]] = field(repr=False)

    def _target_user_id(self, *, other_user: bool) -> int:
        return self.other_user_id if other_user else self.owner_user_id

    def issue_access(self, *, other_user: bool = False, expires_delta: timedelta | None = None) -> str:
        """Mint a real AuthNZ access JWT for one of the two fixture users."""
        user_id, name = (self.other_user_id, "probe-other") if other_user else (self.owner_user_id, "probe-owner")
        return self._issuer.create_access_token(user_id, name, "user", expires_delta=expires_delta)

    async def revoke_access(self, token: str) -> None:
        """Persist an AuthNZ JTI revocation visible to both processes."""
        claims = self._issuer.decode_access_token(token)
        await self._blacklist.insert_blacklisted_token(
            jti=claims["jti"],
            user_id=int(claims["sub"]),
            token_type=_ACCESS_KIND,
            expires_at=datetime.fromtimestamp(claims["exp"], timezone.utc),
            reason="proof-revoked",
            revoked_by=None,
            ip_address=None,
        )

    async def set_user_active(self, *, active: bool, other_user: bool = False) -> None:
        """Persist ``users.is_active`` in the probe's AuthNZ SQLite database."""
        from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

        users = UsersDB(self._pool)
        await users.initialize(ensure_schema=False)
        await users.update_user(self._target_user_id(other_user=other_user), is_active=bool(active))

    async def set_security_lock(self, *, locked: bool, other_user: bool = False) -> None:
        """Persist ``users.security_locked_at`` in the probe's AuthNZ SQLite database."""
        value = datetime.now(timezone.utc).isoformat() if locked else None
        await self._pool.execute(
            "UPDATE users SET security_locked_at = ? WHERE id = ?",
            value,
            self._target_user_id(other_user=other_user),
        )

    async def set_credentials_valid_after(self, valid_after: datetime | None, *, other_user: bool = False) -> None:
        """Persist ``users.credentials_valid_after`` in the probe's AuthNZ SQLite database."""
        if valid_after is None:
            value: str | None = None
        else:
            normalized = (
                valid_after.replace(tzinfo=timezone.utc)
                if valid_after.tzinfo is None
                else valid_after.astimezone(timezone.utc)
            )
            value = normalized.isoformat()
        await self._pool.execute(
            "UPDATE users SET credentials_valid_after = ? WHERE id = ?",
            value,
            self._target_user_id(other_user=other_user),
        )

    async def close_owner(self) -> None:
        """Fence and close the owner listener while leaving the API subprocess alive."""
        await self._close_owner()

    async def request(
        self,
        method: str,
        *,
        operation_id: str,
        params: dict[str, JsonValue] | None = None,
        access_token: str | None = None,
        epoch: int | None = None,
    ) -> dict[str, object]:
        """Send an HTTP command with an AuthNZ Bearer; return the worker's JSON result."""
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        body = {key: value for key, value in self._scope.items() if key != "owner_id"}
        if epoch is not None:
            body["epoch"] = epoch
        async with httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(self.api_socket)),
            trust_env=False,
            timeout=_TIMEOUT + 5,
        ) as client:
            try:
                response = await client.post(
                    f"http://localhost{_PATH}",
                    headers={
                        "Authorization": f"Bearer {self.issue_access() if access_token is None else access_token}"
                    },
                    json={**body, "operation_id": operation_id, "method": method, "params": params or {}},
                )
            except httpx.RequestError:
                raise ProbeRequestError("api_unavailable", 503) from None
        try:
            payload = response.json()
        except ValueError:
            raise ProbeRequestError("api_invalid_response", 502) from None
        if response.is_success:
            if isinstance(payload, dict):
                return payload
            raise ProbeRequestError("api_invalid_response", 502)
        if response.status_code == 401:
            raise ProbeRequestError("authentication_required", 401)
        if response.status_code == 423:
            raise ProbeRequestError("account_locked", 423)
        try:
            detail = payload["detail"] if isinstance(payload, dict) else None
            code = LinkedACPError(detail).code
        except (TypeError, KeyError, ValueError):
            code = "api_denied"
        raise ProbeRequestError(code, response.status_code)


@asynccontextmanager
async def api_probe(
    root: Path,
    session_id: str,
    *,
    dispatch: OwnerDispatcher,
    current_owner: CurrentOwner,
    owner_id: str = "proof-worker",
    generation: int = 1,
    epoch: int = 1,
    deadline: float | None = None,
    socket_receipt_path: Path | None = None,
) -> AsyncIterator[APIProbe]:
    """Run one private probe. Root is a trusted local scratch directory, not caller input.

    The caller keeps the real ACP session alive and owns teardown, receipts and
    method-specific policy. The live policy callback must fail closed and check
    actual worker state, not grant based on the command's asserted IDs alone.
    """
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
    from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand, OwnerServer
    from tldw_Server_API.app.core.AuthNZ.account_lock import (
        AccountSecurityLockedError,
        StaleCredentialError,
        assert_account_not_locked,
    )
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    loop = asyncio.get_running_loop()
    _remaining_deadline(deadline, loop)

    scope = {"owner_id": owner_id, "session_id": session_id, "generation": generation, "epoch": epoch}
    OwnerCommand(**scope, method="lookup", operation_id="probe", params={}, delegation="unsigned")
    auth_key, delegation_key = secrets.token_hex(32), secrets.token_hex(32)
    session_encryption_key = generate_ephemeral_session_key()

    # macOS has a short Unix socket path limit; mkdtemp provisions a private directory.
    with TemporaryDirectory(prefix="acp-auth-", dir=root.resolve()) as auth_dir:
        private = Path(auth_dir)
        sockets = Path(tempfile.mkdtemp(prefix=_SOCKET_PREFIX, dir=_tmp_socket_root()))
        try:
            api_socket, owner_socket = sockets / "api", sockets / "owner"
            if socket_receipt_path is not None:
                _write_socket_receipt(socket_receipt_path, sockets)
            _remaining_deadline(deadline, loop)

            database_url = f"sqlite:///{private / 'users.db'}"
            # Fixed, generated settings only; do not import environment or dotenv into the worker pool.
            settings = Settings.model_construct(
                AUTH_MODE="multi_user",
                DATABASE_URL=database_url,
                JWT_SECRET_KEY=auth_key,
                JWT_ALGORITHM=_ALGORITHM,
                JWT_ISSUER=_ISSUER,
                JWT_AUDIENCE=_ACCESS_AUDIENCE,
                PII_REDACT_LOGS=True,
            )
            issuer, pool = JWTService(settings), DatabasePool(settings)
            await pool.initialize()
            try:
                users = UsersDB(pool)
                await users.initialize(ensure_schema=False)
                user_ids = []
                for name in ("probe-owner", "probe-other"):
                    # No password login or refresh session exists for these fixture users.
                    record = await users.create_user(name, f"{name}@example.invalid", "!", is_verified=True)
                    user_ids.append(int(record["id"]))
                owner_user_id, other_user_id = user_ids
                repo = AuthnzUsersRepo(pool)
                blacklist = AuthnzTokenBlacklistRepo(pool)
                await blacklist.ensure_schema()

                fenced = False

                def _check_gate() -> None:
                    if fenced:
                        raise LinkedACPError("inaccessible_owner")
                    if deadline is not None and _loop_now(loop) >= deadline:
                        raise LinkedACPError("owner_timeout")

                async def verify(command: OwnerCommand) -> bool:
                    _check_gate()
                    try:
                        claims = jwt.decode(
                            command.delegation,
                            delegation_key,
                            algorithms=[_ALGORITHM],
                            issuer=_ISSUER,
                            audience=_audience(scope),
                            options={f"require_{key}": True for key in ("iss", "aud", "sub", "iat", "exp")},
                        )
                        now = int(time.time())
                        if not (
                            type(claims["iat"]) is int
                            and type(claims["exp"]) is int
                            and claims["iat"] <= now < claims["exp"] <= claims["iat"] + _TTL
                            and claims["sub"] == str(owner_user_id)
                            and type(claims.get("access_iat")) is int
                            and isinstance(claims.get("access_jti"), str)
                            and claims["access_jti"]
                            and claims.get("command") == _fingerprint(command)
                        ):
                            return False
                        _check_scope(command, scope)
                        account = await repo.get_user_by_id(owner_user_id)
                        if not account or not account.get("is_active"):
                            return False
                        assert_account_not_locked(account, token_iat=claims["access_iat"])
                        if await blacklist.get_active_expiry_for_jti(claims["access_jti"], datetime.now(timezone.utc)):
                            return False
                    except (JWTError, ValueError, AccountSecurityLockedError, StaleCredentialError):
                        return False
                    _check_gate()
                    allowed = await current_owner(owner_user_id, command)
                    _check_gate()
                    return allowed is True and time.time() < claims["exp"]

                async def guarded_dispatch(command: OwnerCommand) -> dict[str, object]:
                    _check_gate()
                    return await dispatch(command)

                remaining = _remaining_deadline(deadline, loop)
                owner_timeout = float(_TIMEOUT) if remaining is None else min(float(_TIMEOUT), remaining)
                server = OwnerServer(owner_socket, verify=verify, dispatch=guarded_dispatch, timeout=owner_timeout)
                await server.start()
                process: asyncio.subprocess.Process | None = None
                try:
                    remaining = _remaining_deadline(deadline, loop)
                    startup_timeout = _STARTUP_TIMEOUT if remaining is None else min(_STARTUP_TIMEOUT, remaining)
                    process = await _start_api_process(
                        private,
                        api_socket,
                        owner_socket,
                        database_url,
                        {
                            "auth_key": auth_key,
                            "session_encryption_key": session_encryption_key,
                            "delegation_key": delegation_key,
                            "scope": scope,
                            "owner_user_id": owner_user_id,
                        },
                        startup_timeout=startup_timeout,
                    )

                    async def close_owner() -> None:
                        nonlocal fenced
                        fenced = True
                        await server.close()

                    yield APIProbe(
                        owner_user_id,
                        other_user_id,
                        process.pid,
                        api_socket,
                        owner_socket,
                        scope,
                        issuer,
                        blacklist,
                        delegation_key,
                        pool,
                        close_owner,
                    )
                finally:
                    fenced = True
                    try:
                        await server.close()
                    finally:
                        if process is not None:
                            await _stop_api_process(process)
            finally:
                await pool.close()
        finally:
            _cleanup_socket_dir(sockets, _EXPECTED_SOCKET_NAMES)


async def _stop_api_process(process: asyncio.subprocess.Process) -> None:
    """Terminate and reap the proof API subprocess with bounded escalation."""
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=5)
    except TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            process.kill()
        raise


async def _start_api_process(
    root: Path,
    api: Path,
    owner: Path,
    database_url: str,
    bootstrap: dict[str, object],
    *,
    startup_timeout: float = _STARTUP_TIMEOUT,
) -> asyncio.subprocess.Process:
    """Start the isolated proof API subprocess and wait until its Unix socket serves."""
    if startup_timeout <= 0:
        raise TimeoutError
    prepare_proof_authnz_files(root)
    env = build_proof_authnz_env(root, database_url=database_url)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-m",
        _MODULE,
        str(api),
        str(owner),
        cwd=root,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(startup_timeout):
            if process.stdin is None:
                raise ProbeRequestError("api_start_failed", 503)
            process.stdin.write(json.dumps(bootstrap).encode("ascii"))
            await process.stdin.drain()
            process.stdin.close()
            async with httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=str(api)),
                trust_env=False,
                timeout=1,
            ) as client:
                while process.returncode is None:
                    try:
                        if (await client.get("http://localhost/")).status_code == 404:
                            break
                    except httpx.RequestError:
                        pass
                    await asyncio.sleep(0.05)
                else:
                    raise ProbeRequestError("api_start_failed", 503)
    except BaseException:
        await _stop_api_process(process)
        raise
    return process


def _make_app(bootstrap: dict, owner_socket: Path) -> FastAPI:
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_current_user
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
    from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import (
        OWNER_MAX_FRAME_BYTES,
        OwnerCommand,
        OwnerTransport,
    )
    from tldw_Server_API.app.core.AuthNZ.exceptions import InvalidTokenError, TokenExpiredError
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext

    scope = bootstrap["scope"]
    owner_user_id = bootstrap["owner_user_id"]
    transport = OwnerTransport(owner_socket, timeout=_TIMEOUT)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(HTTPException)
    async def _handle_http_exception(request: Request, exc: HTTPException) -> Response:
        if exc.status_code == 400 and exc.detail == "Inactive user":
            return await http_exception_handler(request, HTTPException(403, "inaccessible_owner"))
        return await http_exception_handler(request, exc)

    @app.post(_PATH)
    async def command(request: Request, user: dict = Depends(get_current_user)) -> dict[str, object]:
        auth = getattr(request.state, "auth", None)
        if (
            not isinstance(auth, AuthContext)
            or auth.principal.kind != "user"
            or auth.principal.token_type != _ACCESS_KIND
            or auth.principal.user_id != owner_user_id
            or user.get("id") != owner_user_id
            or not user.get("is_active", True)
            or auth.principal.impersonation
        ):
            raise HTTPException(403, "inaccessible_owner")
        # The dependency already validated the token against current AuthNZ state.
        # Read signed JTI/iat/exp for the worker recheck; never forward the bearer.
        try:
            bearer = request.headers["authorization"].split(maxsplit=1)[1]
            access = get_jwt_service().decode_access_token(bearer)
        except (KeyError, IndexError, InvalidTokenError, TokenExpiredError):
            raise HTTPException(401, "authentication_required") from None
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > OWNER_MAX_FRAME_BYTES:
                raise HTTPException(413, "owner_frame_too_large")
            body.extend(chunk)
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict) or {"owner_id", "delegation"} & payload.keys():
                raise ValueError
            envelope = OwnerCommand(owner_id=scope["owner_id"], delegation="unsigned", **payload)
            _check_scope(envelope, scope)
            now = int(time.time())
            if now >= access["exp"]:
                raise HTTPException(401, "authentication_required")
            delegation = jwt.encode(
                {
                    "iss": _ISSUER,
                    "aud": _audience(scope),
                    "sub": str(owner_user_id),
                    "iat": now,
                    "exp": min(now + _TTL, access["exp"]),
                    "access_jti": access["jti"],
                    "access_iat": access["iat"],
                    "command": _fingerprint(envelope),
                },
                bootstrap["delegation_key"],
                algorithm=_ALGORITHM,
            )
            return await transport.request(envelope.model_copy(update={"delegation": delegation}))
        except (ValidationError, ValueError, RecursionError):
            raise HTTPException(400, "invalid_owner_command") from None
        except LinkedACPError as exc:
            status = {
                "stale_owner_epoch": 409,
                "inaccessible_owner": 403,
                "unsupported_owner_command": 400,
                "invalid_owner_command": 400,
                "owner_frame_too_large": 413,
            }
            raise HTTPException(status.get(exc.code, 503), exc.code) from None

    return app


if __name__ == "__main__":
    import uvicorn

    api_path, worker_path = sys.argv[1:]
    values = json.load(sys.stdin)
    if not isinstance(values, dict):
        raise ValueError("bootstrap payload must be a JSON object")
    auth_key = values.pop("auth_key", None)
    session_encryption_key = values.pop("session_encryption_key", None)
    if not isinstance(auth_key, str) or not auth_key.strip():
        raise ValueError("bootstrap auth_key must be a non-empty string")
    if not isinstance(session_encryption_key, str) or not session_encryption_key.strip():
        raise ValueError("bootstrap session_encryption_key must be a non-empty string")
    os.environ["JWT_SECRET_KEY"] = auth_key
    os.environ["SESSION_ENCRYPTION_KEY"] = session_encryption_key
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(api_path)
        Path(api_path).chmod(0o600)
        app = _make_app(values, Path(worker_path))
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, proxy_headers=False, ws="none", lifespan="off"))
        asyncio.run(server.serve(sockets=[listener]))
