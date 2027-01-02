from __future__ import annotations

from typing import Any

import asyncpg
import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import mcp_catalogs_manage
from tldw_Server_API.app.core.AuthNZ import orgs_teams
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseLockError
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.exceptions import ToolCatalogConflictError


class _LoggerStub:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.debugs: list[str] = []

    def error(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.errors.append(str(message))

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.debugs.append(str(message))


def _assert_sanitized_error_log(logger_stub: _LoggerStub, expected_message: str) -> None:
    assert logger_stub.errors == [expected_message]
    rendered = " ".join(logger_stub.errors)
    assert "/private/" not in rendered
    assert "exploded" not in rendered


def _assert_sanitized_debug_log(logger_stub: _LoggerStub, expected_message: str) -> None:
    assert logger_stub.debugs == [expected_message]
    rendered = " ".join(logger_stub.debugs)
    assert "/private/" not in rendered
    assert "exploded" not in rendered


def _principal(*, user_id: int | None, roles: list[str] | None = None, is_admin: bool = False) -> AuthPrincipal:
    return AuthPrincipal(
        kind="user",
        user_id=user_id,
        roles=roles or [],
        permissions=[],
        is_admin=is_admin,
        org_ids=[],
        team_ids=[],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("scope", "manager_role"), [("org", "owner"), ("team", "lead")])
@pytest.mark.parametrize("status", ["inactive", "pending", "suspended", "", None])
async def test_require_manager_rejects_non_active_membership_status(
    monkeypatch: pytest.MonkeyPatch, scope: str, manager_role: str, status: str | None
) -> None:
    async def _member(**kwargs: Any) -> dict[str, Any]:
        return {"user_id": kwargs["user_id"], "role": manager_role, "status": status}

    monkeypatch.setattr(orgs_teams, f"get_{scope}_member", _member)
    check = mcp_catalogs_manage._require_org_manager if scope == "org" else mcp_catalogs_manage._require_team_manager
    with pytest.raises(HTTPException) as exc:
        await check(_principal(user_id=7), 12)
    assert exc.value.status_code == 403
    assert exc.value.detail == f"{scope.title()} manager role required"


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["org", "team"])
@pytest.mark.parametrize("error", [DatabaseLockError(), asyncpg.PostgresError("storage unavailable")])
async def test_require_manager_fails_closed_on_membership_storage_errors(
    monkeypatch: pytest.MonkeyPatch, scope: str, error: Exception
) -> None:
    async def _fail(**kwargs: Any) -> dict[str, Any] | None:
        raise error

    monkeypatch.setattr(orgs_teams, f"get_{scope}_member", _fail)
    check = mcp_catalogs_manage._require_org_manager if scope == "org" else mcp_catalogs_manage._require_team_manager
    with pytest.raises(HTTPException) as exc:
        await check(_principal(user_id=7), 12)
    assert exc.value.status_code == 403
    assert exc.value.detail == f"{scope.title()} manager role required"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_user_id", [True, False, 0, -1])
async def test_require_manager_rejects_bool_and_non_positive_user_ids(
    monkeypatch: pytest.MonkeyPatch, bad_user_id: Any
) -> None:
    async def _fail_if_called(**kwargs: Any) -> dict[str, Any] | None:
        raise AssertionError("invalid user_id must not query membership")

    monkeypatch.setattr(orgs_teams, "get_org_member", _fail_if_called)
    monkeypatch.setattr(orgs_teams, "get_team_member", _fail_if_called)
    principal = _principal(user_id=1)
    object.__setattr__(principal, "user_id", bad_user_id)
    for check in (mcp_catalogs_manage._require_org_manager, mcp_catalogs_manage._require_team_manager):
        with pytest.raises(HTTPException) as exc:
            await check(principal, 12)
        assert exc.value.status_code == 403


def test_is_active_manager_strips_role_and_rejects_bad_member_user_ids() -> None:
    assert mcp_catalogs_manage._is_active_manager({"user_id": 7, "status": " active ", "role": " Owner "}, 7) is True
    assert mcp_catalogs_manage._is_active_manager({"user_id": True, "status": "active", "role": "owner"}, 1) is False
    assert mcp_catalogs_manage._is_active_manager({"status": "active", "role": "owner"}, 1) is False
    assert mcp_catalogs_manage._is_active_manager({"user_id": None, "status": "active", "role": "owner"}, 1) is False


@pytest.mark.asyncio
async def test_require_org_manager_allows_admin_role_claim_without_membership_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fail_if_called(*args, **kwargs):  # pragma: no cover - should not run
        raise AssertionError("admin principal should bypass org membership lookup")

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.orgs_teams.get_org_member", _fail_if_called)

    await mcp_catalogs_manage._require_org_manager(
        _principal(user_id=None, roles=["admin"], is_admin=False),
        org_id=12,
    )


@pytest.mark.asyncio
async def test_require_org_manager_rejects_boolean_admin_without_claims() -> None:
    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage._require_org_manager(
            _principal(user_id=None, roles=["user"], is_admin=True),
            org_id=12,
        )
    assert exc.value.status_code == 403
    assert exc.value.detail == "Org manager role required"


@pytest.mark.asyncio
async def test_require_org_manager_denies_missing_user_id_for_non_admin() -> None:
    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage._require_org_manager(
            _principal(user_id=None, roles=["user"], is_admin=False),
            org_id=7,
        )
    assert exc.value.status_code == 403
    assert exc.value.detail == "Org manager role required"


@pytest.mark.asyncio
async def test_require_org_manager_membership_backend_failure_log_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _raise_membership_error(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
        raise RuntimeError("org membership backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.orgs_teams.get_org_member", _raise_membership_error)

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage._require_org_manager(
            _principal(user_id=42, roles=["user"], is_admin=False),
            org_id=7,
        )

    assert exc.value.status_code == 403
    assert exc.value.detail == "Org manager role required"
    _assert_sanitized_debug_log(logger_stub, "Org manager check failed")


@pytest.mark.asyncio
async def test_require_team_manager_allows_lead_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fake_team_member(team_id: int, user_id: int) -> dict[str, Any]:
        assert team_id == 88
        assert user_id == 42
        return {"user_id": user_id, "role": "lead", "status": "active"}

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.orgs_teams.get_team_member", _fake_team_member)

    await mcp_catalogs_manage._require_team_manager(
        _principal(user_id=42, roles=["user"], is_admin=False),
        team_id=88,
    )


@pytest.mark.asyncio
async def test_require_team_manager_denies_non_manager_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fake_team_member(team_id: int, user_id: int) -> dict[str, Any]:
        assert team_id == 3
        assert user_id == 42
        return {"user_id": user_id, "role": "member", "status": "active"}

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.orgs_teams.get_team_member", _fake_team_member)

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage._require_team_manager(
            _principal(user_id=42, roles=["user"], is_admin=False),
            team_id=3,
        )
    assert exc.value.status_code == 403
    assert exc.value.detail == "Team manager role required"


@pytest.mark.asyncio
async def test_require_team_manager_membership_backend_failure_log_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _raise_membership_error(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
        raise RuntimeError("team membership backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.orgs_teams.get_team_member", _raise_membership_error)

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage._require_team_manager(
            _principal(user_id=42, roles=["user"], is_admin=False),
            team_id=3,
        )

    assert exc.value.status_code == 403
    assert exc.value.detail == "Team manager role required"
    _assert_sanitized_debug_log(logger_stub, "Team manager check failed")


@pytest.mark.asyncio
async def test_get_scoped_catalog_rejects_wrong_org_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fake_get_tool_catalog(_db, catalog_id: int):
        assert catalog_id == 5
        return {"id": 5, "org_id": 99, "team_id": None}

    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "get_tool_catalog",
        _fake_get_tool_catalog,
    )

    result = await mcp_catalogs_manage._get_scoped_catalog(
        db=object(),
        catalog_id=5,
        org_id=7,
    )
    assert result is None


@pytest.mark.asyncio
async def test_create_org_tool_catalog_maps_service_conflict_to_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _allow_manager(*_args, **_kwargs):
        return None

    async def _raise_conflict(*_args, **_kwargs):
        raise ToolCatalogConflictError("exists")

    monkeypatch.setattr(mcp_catalogs_manage, "_require_org_manager", _allow_manager)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "create_tool_catalog",
        _raise_conflict,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.create_org_tool_catalog(
            org_id=7,
            payload=mcp_catalogs_manage.ToolCatalogCreateRequest(name="dup-cat"),
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )
    assert exc.value.status_code == 409
    assert exc.value.detail == "Catalog already exists"


@pytest.mark.asyncio
async def test_list_org_tool_catalogs_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("org catalog backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_org_manager", _allow_manager)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "list_tool_catalogs",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.list_org_tool_catalogs(
            org_id=7,
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to list org tool catalogs"
    _assert_sanitized_error_log(logger_stub, "Failed to list org tool catalogs")


@pytest.mark.asyncio
async def test_create_org_tool_catalog_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("org catalog backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_org_manager", _allow_manager)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "create_tool_catalog",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.create_org_tool_catalog(
            org_id=7,
            payload=mcp_catalogs_manage.ToolCatalogCreateRequest(name="new-cat"),
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to create tool catalog"
    _assert_sanitized_error_log(logger_stub, "Failed to create org tool catalog")


@pytest.mark.asyncio
async def test_list_team_tool_catalogs_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("team catalog backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_team_manager", _allow_manager)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "list_tool_catalogs",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.list_team_tool_catalogs(
            team_id=11,
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to list team tool catalogs"
    _assert_sanitized_error_log(logger_stub, "Failed to list team tool catalogs")


@pytest.mark.asyncio
async def test_create_team_tool_catalog_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("team catalog backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_team_manager", _allow_manager)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "create_tool_catalog",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.create_team_tool_catalog(
            team_id=11,
            payload=mcp_catalogs_manage.ToolCatalogCreateRequest(name="new-cat"),
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to create tool catalog"
    _assert_sanitized_error_log(logger_stub, "Failed to create team tool catalog")


@pytest.mark.asyncio
async def test_add_org_catalog_entry_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _scoped_catalog(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"id": 5, "org_id": 7, "team_id": None}

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("org catalog entry backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_org_manager", _allow_manager)
    monkeypatch.setattr(mcp_catalogs_manage, "_get_scoped_catalog", _scoped_catalog)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "add_tool_catalog_entry",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.add_org_catalog_entry(
            org_id=7,
            catalog_id=5,
            payload=mcp_catalogs_manage.ToolCatalogEntryCreateRequest(tool_name="tool.echo"),
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to add tool catalog entry"
    _assert_sanitized_error_log(logger_stub, "Failed to add org tool catalog entry")


@pytest.mark.asyncio
async def test_add_team_catalog_entry_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _scoped_catalog(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"id": 5, "org_id": None, "team_id": 11}

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("team catalog entry backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_team_manager", _allow_manager)
    monkeypatch.setattr(mcp_catalogs_manage, "_get_scoped_catalog", _scoped_catalog)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "add_tool_catalog_entry",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.add_team_catalog_entry(
            team_id=11,
            catalog_id=5,
            payload=mcp_catalogs_manage.ToolCatalogEntryCreateRequest(tool_name="tool.echo"),
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to add tool catalog entry"
    _assert_sanitized_error_log(logger_stub, "Failed to add team tool catalog entry")


@pytest.mark.asyncio
async def test_delete_org_tool_catalog_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _scoped_catalog(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"id": 5, "org_id": 7, "team_id": None}

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("org catalog delete backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_org_manager", _allow_manager)
    monkeypatch.setattr(mcp_catalogs_manage, "_get_scoped_catalog", _scoped_catalog)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "delete_tool_catalog",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.delete_org_tool_catalog(
            org_id=7,
            catalog_id=5,
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to delete tool catalog"
    _assert_sanitized_error_log(logger_stub, "Failed to delete org tool catalog")


@pytest.mark.asyncio
async def test_delete_org_catalog_entry_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _scoped_catalog(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"id": 5, "org_id": 7, "team_id": None}

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("org catalog entry delete backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_org_manager", _allow_manager)
    monkeypatch.setattr(mcp_catalogs_manage, "_get_scoped_catalog", _scoped_catalog)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "delete_tool_catalog_entry",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.delete_org_catalog_entry(
            org_id=7,
            catalog_id=5,
            tool_name="tool.echo",
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to delete tool catalog entry"
    _assert_sanitized_error_log(logger_stub, "Failed to delete org tool catalog entry")


@pytest.mark.asyncio
async def test_delete_team_tool_catalog_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _scoped_catalog(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"id": 5, "org_id": None, "team_id": 11}

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("team catalog delete backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_team_manager", _allow_manager)
    monkeypatch.setattr(mcp_catalogs_manage, "_get_scoped_catalog", _scoped_catalog)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "delete_tool_catalog",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.delete_team_tool_catalog(
            team_id=11,
            catalog_id=5,
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to delete tool catalog"
    _assert_sanitized_error_log(logger_stub, "Failed to delete team tool catalog")


@pytest.mark.asyncio
async def test_delete_team_catalog_entry_sanitizes_generic_error_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()

    async def _allow_manager(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _scoped_catalog(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"id": 5, "org_id": None, "team_id": 11}

    async def _raise_backend_error(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("team catalog entry delete backend exploded at /private/mcp-catalogs.db")

    monkeypatch.setattr(mcp_catalogs_manage, "logger", logger_stub)
    monkeypatch.setattr(mcp_catalogs_manage, "_require_team_manager", _allow_manager)
    monkeypatch.setattr(mcp_catalogs_manage, "_get_scoped_catalog", _scoped_catalog)
    monkeypatch.setattr(
        mcp_catalogs_manage.admin_tool_catalog_service,
        "delete_tool_catalog_entry",
        _raise_backend_error,
    )

    with pytest.raises(HTTPException) as exc:
        await mcp_catalogs_manage.delete_team_catalog_entry(
            team_id=11,
            catalog_id=5,
            tool_name="tool.echo",
            principal=_principal(user_id=42, roles=["lead"], is_admin=False),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to delete tool catalog entry"
    _assert_sanitized_error_log(logger_stub, "Failed to delete team tool catalog entry")
