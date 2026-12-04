"""Test-only, same-host AuthNZ API ingress for an existing Jobs-owned session.

``api_probe(root, session_id, dispatch=..., current_owner=...)`` starts the
owner listener on the caller's event loop and a separate FastAPI process. The
controller supplies the already-running dispatch and an asynchronous resource
policy check ``(authnz_user_id, OwnerCommand) -> bool``. Call ``probe.request``
to exercise the API. No production route, runtime launch, or proof verdict.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import socket
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from jose import JWTError, jwt
from pydantic import JsonValue, ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import (
    OWNER_MAX_FRAME_BYTES,
    OwnerCommand,
    OwnerDispatcher,
    OwnerServer,
    OwnerTransport,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo

CurrentOwner = Callable[[int, OwnerCommand], Awaitable[bool]]
_ALGORITHM = "HS256"
_ISSUER = "task13379-proof-api"
_ACCESS_AUDIENCE = "task13379-proof-access"
_ACCESS_KIND = "access"
_TTL = 15
_TIMEOUT = 30
_PATH = "/probe/command"
_MODULE = "tldw_Server_API.tests.Chat_Macros.acp_proof_auth"


class ProbeRequestError(RuntimeError):
    """A sanitized API denial or transport failure; never holds request data."""

    def __init__(self, code: str, status_code: int) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


def _fingerprint(command: OwnerCommand) -> str:
    raw = json.dumps(
        command.model_dump(exclude={"delegation"}), sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _audience(scope: dict[str, str | int]) -> str:
    return f"task13379-proof-owner:{scope['owner_id']}"


def _check_scope(command: OwnerCommand, scope: dict[str, str | int]) -> None:
    if any(getattr(command, key) != value for key, value in scope.items() if key != "epoch"):
        raise LinkedACPError("inaccessible_owner")
    if command.epoch != scope["epoch"]:
        raise LinkedACPError("stale_owner_epoch")
    if command.method == "create":
        raise LinkedACPError("unsupported_owner_command")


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
        try:
            code = LinkedACPError(payload["detail"]).code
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
) -> AsyncIterator[APIProbe]:
    """Run one private probe. Root is a trusted local scratch directory, not caller input.

    The caller keeps the real ACP session alive and owns teardown, receipts and
    method-specific policy. The live policy callback must fail closed and check
    actual worker state, not grant based on the command's asserted IDs alone.
    """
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

    scope = {"owner_id": owner_id, "session_id": session_id, "generation": generation, "epoch": epoch}
    OwnerCommand(**scope, method="lookup", operation_id="probe", params={}, delegation="unsigned")
    auth_key, delegation_key = secrets.token_hex(32), secrets.token_hex(32)
    # macOS has a short Unix socket path limit; mkdtemp provisions a private directory.
    with (
        TemporaryDirectory(prefix="acp-auth-", dir=root.resolve()) as auth_dir,
        TemporaryDirectory(
            prefix="acpa-",
            dir=Path(os.path.realpath("/tmp")),  # nosec B108
        ) as socket_dir,
    ):
        private, sockets = Path(auth_dir), Path(socket_dir)
        api_socket, owner_socket = sockets / "api", sockets / "owner"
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

            async def verify(command: OwnerCommand) -> bool:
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
                allowed = await current_owner(owner_user_id, command)
                return allowed is True and time.time() < claims["exp"]

            server = OwnerServer(owner_socket, verify=verify, dispatch=dispatch, timeout=_TIMEOUT)
            await server.start()
            try:
                async with _api_process(
                    private,
                    api_socket,
                    owner_socket,
                    database_url,
                    {
                        "auth_key": auth_key,
                        "delegation_key": delegation_key,
                        "scope": scope,
                        "owner_user_id": owner_user_id,
                    },
                ) as api_pid:
                    yield APIProbe(
                        owner_user_id,
                        other_user_id,
                        api_pid,
                        api_socket,
                        owner_socket,
                        scope,
                        issuer,
                        blacklist,
                        delegation_key,
                    )
            finally:
                await server.close()
        finally:
            await pool.close()


@asynccontextmanager
async def _api_process(
    root: Path,
    api: Path,
    owner: Path,
    database_url: str,
    bootstrap: dict[str, object],
) -> AsyncIterator[int]:
    for filename in ("config.txt", "empty.env"):
        (root / filename).touch(mode=0o600)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-m",
        _MODULE,
        str(api),
        str(owner),
        cwd=root,
        env={
            "PATH": os.defpath,
            "HOME": str(root),
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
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
        },
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(20):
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
        yield process.pid
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()


def _make_app(bootstrap: dict, owner_socket: Path) -> FastAPI:
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_current_user
    from tldw_Server_API.app.core.AuthNZ.exceptions import InvalidTokenError, TokenExpiredError
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext

    scope = bootstrap["scope"]
    owner_user_id = bootstrap["owner_user_id"]
    transport = OwnerTransport(owner_socket, timeout=_TIMEOUT)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.post(_PATH)
    async def command(request: Request, user: dict = Depends(get_current_user)) -> dict[str, object]:
        auth = getattr(request.state, "auth", None)
        if (
            not isinstance(auth, AuthContext)
            or auth.principal.kind != "user"
            or auth.principal.token_type != _ACCESS_KIND
            or auth.principal.user_id != owner_user_id
            or user.get("id") != owner_user_id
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
            status = {"stale_owner_epoch": 409, "inaccessible_owner": 403, "unsupported_owner_command": 400}
            raise HTTPException(status.get(exc.code, 503), exc.code) from None

    return app


if __name__ == "__main__":
    import uvicorn

    api_path, worker_path = sys.argv[1:]
    values = json.load(sys.stdin)
    os.environ["JWT_SECRET_KEY"] = values.pop("auth_key")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(api_path)
        Path(api_path).chmod(0o600)
        app = _make_app(values, Path(worker_path))
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, proxy_headers=False, ws="none", lifespan="off"))
        asyncio.run(server.serve(sockets=[listener]))
