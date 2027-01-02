"""Seed a private live Workspace clone, or verify access after indexing."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import stat
import time
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
from loguru import logger

TARGET = "Lighthouse maintenance log"
SIBLING = "Orchard planting log"
MARKER = "quartzlantern"
QUERY = "quartzlantern lighthouse"


def _environment() -> tuple[Path, str]:
    """Reject non-loopback servers and databases outside the coordinator's sandbox."""
    directory = Path(os.environ["TLDW_VECTOR_UAT_DIR"])
    sentinel = directory / ".vector-uat"
    if not (
        directory.is_absolute()
        and not directory.is_symlink()
        and directory.is_dir()
        and directory.stat().st_uid == os.getuid()
        and stat.S_IMODE(directory.stat().st_mode) == 0o700
        and sentinel.is_file()
        and not sentinel.is_symlink()
    ):
        raise ValueError("invalid vector fixture directory")
    root = directory.resolve()
    api = os.environ["TLDW_VECTOR_UAT_API"]
    if not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]{1,5}", api):
        raise ValueError("invalid vector API")
    db = os.environ["DATABASE_URL"]
    if os.environ["AUTH_MODE"] != "multi_user" or not db.startswith("sqlite:////") or os.getenv("JOBS_DB_URL"):
        raise ValueError("expected multi-user SQLite")
    for path in (db.removeprefix("sqlite:///"), os.environ["USER_DB_BASE_DIR"], os.environ["JOBS_DB_PATH"]):
        if not Path(path).is_absolute() or root not in Path(path).resolve().parents:
            raise ValueError("database outside fixture")
    return root, api + "/api/v1/"


async def _accounts() -> tuple[dict[str, Any], int]:
    """Create regular users and share one organization between only two of them."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.membership_writer import (
        TrustedMembershipReason,
        TrustedMembershipWriteContext,
    )
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo as rbac
    from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    pool = await get_db_pool()
    accounts = {}
    try:
        users = UsersDB(pool)
        await users.initialize()
        roles = AuthnzUsersRepo(db_pool=pool)
        for name in ("owner", "recipient", "outsider"):
            username = f"vector_{name}"
            password = secrets.token_urlsafe(24) + "Aa7!"
            row = await users.create_user(
                username=username,
                email=f"{username}@example.com",
                password_hash=hash_password(password),
                role="user",
                is_active=True,
                is_verified=True,
            )
            uid = int(row["id"] if isinstance(row, dict) else row)
            await roles.assign_role_if_missing(user_id=uid, role_name="user")
            if not await roles.has_role_assignment(user_id=uid, role_name="user") or await roles.has_role_assignment(
                user_id=uid, role_name="admin"
            ):
                raise RuntimeError("invalid fixture roles")
            accounts[name] = {"id": uid, "username": username, "password": password}
        async with pool.transaction() as conn:
            for permission in ("sharing.read", "workspaces.sources.index"):
                grant = await rbac.ensure_permission(
                    conn,
                    is_postgres=False,
                    name=permission,
                    description=permission,
                    category=permission.split(".")[0],
                )
                if not grant:
                    raise RuntimeError("missing permission")
                await rbac.upsert_user_override(
                    conn,
                    is_postgres=False,
                    user_id=accounts["recipient"]["id"],
                    permission_id=grant["id"],
                    granted=True,
                    expires_at=None,
                )
        orgs = AuthnzOrgsTeamsRepo(db_pool=pool)
        context = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
        org = await orgs.create_organization_with_owner_membership(
            name="Vector acceptance",
            owner_user_id=accounts["owner"]["id"],
            context=context,
        )
        org_id = int(org["id"])
        await orgs.add_org_member(org_id=org_id, user_id=accounts["recipient"]["id"], context=context)
        return accounts, org_id
    finally:
        await reset_db_pool()


def _original(owner: int) -> tuple[str, int]:
    """Attach exactly two pre-chunked documents, without scheduling ingestion."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database

    workspace = str(uuid4())
    db = CharactersRAGDB(db_path=str(DatabasePaths.get_chacha_db_path(owner)), client_id=str(owner))
    media = create_media_database(str(owner), db_path=str(DatabasePaths.get_media_db_path(owner)))
    try:
        db.workspace_store.upsert_workspace(workspace, "Field notebooks")
        # A private, unattached row offsets per-user SQLite IDs so the original
        # target cannot be confused with either of the two recipient media.
        documents = (
            ("Private log", "Unshared inventory."),
            (SIBLING, "Cedarbasket: the orchard crew planted apple trees in late March."),
            (TARGET, f"The {MARKER} lighthouse uses a brass lens. Its beacon flashes every seventeen seconds."),
        )
        for title, content in documents:
            media_id, _, _ = media.add_media_with_keywords(
                url=f"http://127.0.0.1/{uuid4()}",
                title=title,
                media_type="document",
                content=content,
                keywords=[],
                owner_user_id=owner,
                chunks=[{"text": content, "start_char": 0, "end_char": len(content), "chunk_type": "semantic"}],
            )
            if title in (TARGET, SIBLING):
                db.workspace_store.add_workspace_source(
                    workspace,
                    {
                        "id": str(uuid4()),
                        "media_id": media_id,
                        "title": title,
                        "source_type": "document",
                        "position": int(title == SIBLING),
                    },
                )
        return workspace, int(media_id)
    finally:
        media.close_connection()
        db.close_all_connections()


def _request(
    client: httpx.Client,
    user: dict[str, Any],
    method: str,
    path: str,
    **kwargs: Any,
) -> Any:
    """Authenticate each request independently and never log response bodies."""
    client.cookies.clear()
    headers = kwargs.pop("headers", {})
    if "token" in user:
        headers["Authorization"] = "Bearer " + user["token"]
        headers["X-TLDW-Expected-User-ID"] = str(user["id"])
    response = client.request(method, path, headers=headers, **kwargs)
    response.raise_for_status()
    return response.json()


def _clone(client: httpx.Client, fixture: dict[str, Any], org_id: int) -> str:
    """Share as owner and wait for the recipient's standalone clone worker."""
    shared = _request(
        client,
        fixture["owner"],
        "POST",
        f"sharing/workspaces/{fixture['original_workspace_id']}/share",
        json={"share_scope_type": "org", "share_scope_id": org_id, "allow_clone": True},
    )
    recipient = fixture["recipient"]
    path = f"sharing/shared-with-me/{int(shared['id'])}/clone"
    operation = _request(
        client,
        recipient,
        "POST",
        path,
        headers={"Idempotency-Key": str(uuid4())},
        json={"name": "Copied field notebooks"},
    )
    deadline = time.monotonic() + 120
    while operation["status"] in {"queued", "running"}:
        if time.monotonic() >= deadline:
            raise TimeoutError("clone worker")
        time.sleep(1)
        operation = _request(client, recipient, "GET", f"{path}/{operation['operation_id']}")
    if operation["status"] != "succeeded":
        raise RuntimeError("clone failed")
    workspace_id = operation.get("workspace_id")
    if not isinstance(workspace_id, str) or not workspace_id.strip():
        raise RuntimeError("missing cloned workspace id")
    return workspace_id


def _seed(client: httpx.Client, root: Path) -> None:
    """Publish credentials only after checking copied identities and selection."""
    fixture, org_id = asyncio.run(_accounts())
    for user in fixture.values():
        login = _request(
            client,
            user,
            "POST",
            "auth/login",
            data={"username": user["username"], "password": user["password"]},
        )
        user["token"] = login["access_token"]
    fixture["original_workspace_id"], fixture["original_id"] = _original(fixture["owner"]["id"])
    fixture["workspace_id"] = _clone(client, fixture, org_id)
    recipient = fixture["recipient"]
    path = f"workspaces/{fixture['workspace_id']}/sources"
    rows = _request(client, recipient, "GET", path)
    if len(rows) != 2:
        raise RuntimeError("expected two copied sources")
    sources = {row["title"]: row for row in rows}
    target, sibling = sources[TARGET], sources[SIBLING]
    fixture.update(
        source_id=target["id"],
        media_id=int(target["media_id"]),
        sibling_source_id=sibling["id"],
        sibling_id=int(sibling["media_id"]),
        query=QUERY,
        marker=MARKER,
    )
    if len({fixture["media_id"], fixture["sibling_id"], fixture["original_id"]}) != 3:
        raise RuntimeError("ambiguous media IDs")
    _request(client, recipient, "PUT", path + "/selection", json={"selected_ids": [target["id"]]})
    selected = _request(client, recipient, "GET", path)
    if {row["id"]: row["selected"] for row in selected} != {target["id"]: True, sibling["id"]: False}:
        raise RuntimeError("selection not persisted")
    fd = os.open(root / "fixture.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(fixture, handle)


def _verify(client: httpx.Client, root: Path) -> None:
    """Require recipient success on the exact resources before testing denials."""
    from tldw_Server_API.app.core import workspace_vector_contract as contract
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    fixture = json.loads((root / "fixture.json").read_text(encoding="utf-8"))
    job_uuid = str(UUID((root / "job.txt").read_text(encoding="ascii").strip()))
    recipient = fixture["recipient"]
    job = JobManager().get_job_or_archived_by_uuid(
        job_uuid,
        domain=contract.DOMAIN,
        owner_user_id=str(recipient["id"]),
    )
    if not job or job["job_type"] != contract.JOB_TYPE:
        raise RuntimeError("missing recipient vector job")
    payload = job["payload"]
    if isinstance(payload, str):
        payload = json.loads(payload)
    if any(payload[key] != fixture[key] for key in ("workspace_id", "source_id")):
        raise RuntimeError("job belongs to another source")
    workspace = f"workspaces/{fixture['workspace_id']}"
    job_path = f"media/ingest/jobs/{int(job['id'])}"
    if _request(client, recipient, "GET", workspace)["id"] != fixture["workspace_id"]:
        raise RuntimeError("wrong recipient workspace")
    if _request(client, recipient, "GET", job_path)["uuid"] != job_uuid:
        raise RuntimeError("wrong recipient job")
    for name in ("owner", "outsider"):
        for path in (workspace, job_path):
            try:
                _request(client, fixture[name], "GET", path)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (403, 404):
                    raise
            else:
                raise RuntimeError("foreign resource visible")


def main() -> None:
    """Run the selected phase without dumping credentials or content on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seed", "verify"), nargs="?", default="seed")
    phase = parser.parse_args().phase
    logger.remove()
    try:
        root, base = _environment()
        with httpx.Client(base_url=base, timeout=30, trust_env=False) as client:
            (_seed if phase == "seed" else _verify)(client, root)
    except httpx.HTTPStatusError as exc:
        raise SystemExit(
            f"{phase}: {exc.request.method} {exc.request.url.path}: HTTP {exc.response.status_code}"
        ) from None
    except Exception as exc:  # noqa: BLE001 - never expose database or credential-bearing errors
        frame = exc.__traceback__
        while frame and frame.tb_next and frame.tb_next.tb_frame.f_code.co_filename == __file__:
            frame = frame.tb_next
        line = frame.tb_lineno if frame else 0
        raise SystemExit(f"{phase}: {type(exc).__name__} at seed.py:{line}") from None
    print(f"vector fixture {phase} passed")


if __name__ == "__main__":
    main()
