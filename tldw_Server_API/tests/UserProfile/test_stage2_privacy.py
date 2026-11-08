"""Real lower faults traverse typed transactions and all five adapter boundaries."""

import sqlite3
import traceback
from dataclasses import fields, replace
from types import SimpleNamespace
from uuid import uuid4

import aiosqlite
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import users
from tldw_Server_API.app.api.v1.endpoints.admin import admin_profiles
from tldw_Server_API.app.api.v1.utils.exception_handlers import global_unhandled_exception_handler
from tldw_Server_API.app.api.v2.endpoints import user_profiles as v2
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import EvaluationLimitChange
from tldw_Server_API.app.core.Evaluations.rate_limit_config_process import ConfigProcessRunner
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import SetEvaluationLimits
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileOutcome
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.app.services import admin_profiles_service as admin
from tldw_Server_API.app.services.standalone_profile_runtime import standalone_profile_runtime
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

FAILED = "profile_update_execution_failed"
CASES = (
    ("unique", "v2", 422, ProfileOutcome.EXECUTION_FAILED),
    ("busy", "v1", 503, ProfileOutcome.DATABASE_BUSY),
    ("membership", "admin", 500, ProfileOutcome.EXECUTION_FAILED),
    ("effect_timeout", "admin", 503, ProfileOutcome.REQUIRED_EFFECT_FAILED),
    ("commit", "deprecated", 500, ProfileOutcome.EXECUTION_FAILED),
    ("unexpected", "chatbooks", None, ProfileOutcome.EXECUTION_FAILED),
)
EXPECTED_METRICS = {
    "unique": [
        ("profile_rollback_total", {"code": "profile_update_invalid"}),
        ("profile_transaction_failure_total", {"phase": "body", "code": "profile_update_invalid"}),
    ],
    "busy": [
        ("profile_database_busy_total", {"phase": "entry"}),
        ("profile_transaction_failure_total", {"phase": "entry", "code": "database_busy"}),
    ],
    "membership": [
        ("profile_rollback_total", {"code": FAILED}),
        ("profile_transaction_failure_total", {"phase": "body", "code": FAILED}),
    ],
    "effect_timeout": [
        ("profile_rollback_total", {"code": "profile_update_dependency_unavailable"}),
        ("profile_required_effect_failure_total", {"effect": "set_evaluation_limits"}),
        (
            "profile_transaction_failure_total",
            {"phase": "body", "code": "profile_update_dependency_unavailable"},
        ),
    ],
    "commit": [("profile_commit_failure_total", {"code": FAILED})],
    "unexpected": [("profile_transaction_failure_total", {"phase": "entry", "code": FAILED})],
}


@pytest_asyncio.fixture
async def privacy_runtime(fresh_services, monkeypatch):
    """Use the actual published owner/pool/service and production metric observer."""
    registry = metrics_manager.MetricsRegistry()
    monkeypatch.setattr(metrics_manager, "get_metrics_registry", lambda: registry)
    async with standalone_profile_runtime() as root:
        pool = root._pool
        yield pool, await helpers.seed_accounts(pool), root, registry


async def snapshot(pool, target):
    """Read committed state independently of the command result."""
    return (
        await ProfileVersionGateway(pool).read(target),
        await pool.fetchone("SELECT email, storage_quota_mb FROM users WHERE id=?", (target,)),
        await UserProfileOverridesRepo(pool).list_overrides_for_user(target),
        await pool.fetchall("SELECT * FROM org_members WHERE user_id=? ORDER BY org_id", (target,)),
    )


def capture_log(message, logs):
    """Include structured extras and framework-visible exception chains, not just text."""
    record = message.record
    logs.append(str(message) + repr(record["extra"]))
    if record["exception"] is not None:
        logs.extend(traceback.format_exception(record["exception"].value))


@pytest.mark.parametrize("fault,adapter,status,outcome", CASES, ids=[case[0] for case in CASES])
async def test_lower_fault_to_adapter_is_private_and_metrics_are_closed(
    privacy_runtime, monkeypatch, tmp_path, caplog, fault, adapter, status, outcome
):
    pool, (actor, target, org, team), root, registry = privacy_runtime
    marker = uuid4().hex
    private = (
        f"task18-{marker}@example.com",
        f"task18-user-{marker}",
        f"synthetic-credential-{marker}",
        str(tmp_path / f"private-{marker}.db"),
    )
    raw = "lower-fault " + " ".join(private)
    events, results, plans, audits, logs, hits, lifecycle = [], [], [], [], [], [], []
    observer = root.service._observe

    def observe(name, labels):
        events.append((name, dict(labels)))
        observer(name, labels)

    root.service._observe = root._effects._observe = observe
    original_apply = root.service.apply
    original_plan = root.service._planner.plan

    async def apply(command):
        result = await original_apply(command)
        results.append(result)
        return result

    async def plan(*args, **kwargs):
        planned = await original_plan(*args, **kwargs)
        if fault == "effect_timeout":
            # Exercise the closed required-effect mechanism, not a new public limits writer.
            planned = replace(
                planned,
                effects=(
                    SetEvaluationLimits(user_id=target, changes=(EvaluationLimitChange(field="burst_size", value=2),)),
                ),
            )
        plans.append(repr(planned))
        return planned

    monkeypatch.setattr(root.service, "apply", apply)
    monkeypatch.setattr(root.service._planner, "plan", plan)

    async def audit(*args, **kwargs):
        audits.append(kwargs)

    async def context(*args, **kwargs):
        return {"id": target, "is_active": True, "is_verified": True, "email": "old@example.invalid"}

    async def scope(*args, **kwargs):
        return None

    monkeypatch.setattr(users, "_resolve_user_context", context)
    monkeypatch.setattr(v2, "_require_principal_active_verified", context)
    monkeypatch.setattr(admin.admin_scope_service, "enforce_admin_user_scope", scope)
    monkeypatch.setattr(users, "_emit_user_profile_audit_event", audit)
    monkeypatch.setattr(v2, "_emit_user_profile_audit_event", audit)
    monkeypatch.setattr(admin_profiles, "_get_emit_admin_audit_event", lambda: audit)
    principal = AuthPrincipal(
        kind="user",
        user_id=actor if adapter == "admin" else target,
        roles=["admin", "user"],
        is_admin=True,
        active_org_id=org,
        active_team_id=team,
    )
    app = FastAPI()
    app.include_router(users.router, prefix="/api/v1")
    app.include_router(v2.router, prefix="/api/v2")
    app.include_router(admin_profiles.router, prefix="/api/v1/admin")
    app.add_exception_handler(Exception, global_unhandled_exception_handler)
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: principal

    db = UsersDB(pool)
    await db.initialize(ensure_schema=False)
    await db.update_user(actor, role="admin")
    if fault == "unique":
        await db.update_user(actor, email=private[0])
    before = await snapshot(pool, target)
    updates = [("preferences.ui.theme", raw), ("identity.email", private[0])]
    if fault == "membership":
        updates.append(("memberships.orgs.role", {"org_id": org, "role": "admin"}))
    original_execute = aiosqlite.Connection._execute

    async def execute(conn, fn, *args, **kwargs):
        sql = args[0] if args and isinstance(args[0], str) else ""
        if fn.__name__ in {"rollback", "commit", "close"}:
            lifecycle.append(fn.__name__)
        if fault in {"busy", "unexpected"} and sql == "BEGIN IMMEDIATE":
            hits.append(fault)
            if fault == "busy":
                raise sqlite3.OperationalError("database is locked " + raw)
            raise RuntimeError(raw)
        if fault == "commit" and fn.__name__ == "commit":
            hits.append(fault)
            raise RuntimeError(raw)
        if fault == "membership" and sql.startswith("UPDATE main.org_members SET role"):
            hits.append(fault)
            raise RuntimeError(raw)
        try:
            return await original_execute(conn, fn, *args, **kwargs)
        except sqlite3.IntegrityError as error:
            if fault != "unique" or not sql.startswith("UPDATE main.users SET email"):
                raise
            hits.append(fault)
            # Retain the real SQLite uniqueness metadata while poisoning backend text.
            poisoned = sqlite3.IntegrityError(raw)
            poisoned.sqlite_errorcode = error.sqlite_errorcode
            poisoned.sqlite_errorname = error.sqlite_errorname
            raise poisoned from None

    async def timeout(runner, operation, payload):
        assert operation == "reserve" and payload["user_id"] == str(target)
        hits.append("effect_timeout")
        raise TimeoutError(raw)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    sink = logger.add(lambda message: capture_log(message, logs), diagnose=False)
    try:
        with monkeypatch.context() as injection:
            injection.setattr(aiosqlite.Connection, "_execute", execute)
            if fault == "effect_timeout":
                injection.setattr(ConfigProcessRunner, "run", timeout)
            if adapter == "chatbooks":
                from tldw_Server_API.app.core.Chatbooks.exceptions import ValidationError

                with pytest.raises(ValidationError) as caught:
                    await ChatbookService._restore_account_state_payloads(
                        SimpleNamespace(user_id_int=target),
                        {
                            "account_profile": {"profile": {"identity.email": private[0]}},
                            "account_settings": {"overrides": {"preferences.ui.theme": raw}},
                        },
                    )
                exposed_response = "".join(traceback.format_exception(caught.value))
                assert str(caught.value) == "Destination rejected one or more account profile/settings values"
            else:
                paths = {
                    "v1": "/api/v1/users/me/profile",
                    "v2": "/api/v2/users/me/profile",
                    "admin": f"/api/v1/admin/users/{target}/profile",
                    "deprecated": "/api/v1/users/me",
                }
                payload = (
                    {"email": private[0]}
                    if adapter == "deprecated"
                    else {"updates": [{"key": key, "value": value} for key, value in updates]}
                )
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    response = await client.request(
                        "PUT" if adapter == "deprecated" else "PATCH",
                        paths[adapter],
                        json=payload,
                        headers={"X-Request-ID": "task18-private-fault"},
                    )
                assert response.status_code == status
                if fault == "busy":
                    assert response.headers["Retry-After"] == str(root.service._retry_after_seconds)
                assert "Deprecation" not in response.headers
                exposed_response = response.text + repr(dict(response.headers))
    finally:
        logger.remove(sink)

    assert hits and set(hits) == {fault}
    assert len(results) == 1 and results[0].outcome is outcome
    assert results[0].applied_keys == () and results[0].profile_version is None
    assert await snapshot(pool, target) == before
    if fault not in {"busy", "unexpected"}:
        assert "rollback" in lifecycle and lifecycle[-1] == "close"
    assert audits == []
    assert events == EXPECTED_METRICS[fault]
    samples = [
        (name, sample.labels, sample.value)
        for name, values in registry.values.items()
        if name.startswith("profile_")
        for sample in values
    ]
    assert samples == [(name, labels, 1.0) for name, labels in EXPECTED_METRICS[fault]]
    result_fields = {field.name: getattr(results[0], field.name) for field in fields(results[0])}
    exposed = exposed_response + repr(result_fields) + repr(plans) + repr(events) + repr(samples) + repr(audits)
    exposed += "".join(logs) + caplog.text
    assert all(value not in exposed for value in (*private, raw)), "Private lower-layer data escaped"
