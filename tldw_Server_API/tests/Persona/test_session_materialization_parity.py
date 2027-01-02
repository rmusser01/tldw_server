"""Exercise the persisted session contract across Persona REST, Live and WebSocket adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import persona as rest
from tldw_Server_API.app.core import config, feature_flags
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.Persona import live_stream_helpers as stream
from tldw_Server_API.app.core.Persona import session_manager
from tldw_Server_API.app.core.Persona import session_materialization as core
from tldw_Server_API.app.core.Persona.policy_evaluator import normalize_policy_rules

_RULES = [
    {"rule_type": "conversation_id", "rule_value": "conv-a", "include": True},
    {"rule_type": "media_tag", "rule_value": "science", "include": True},
    {"rule_type": "media_id", "rule_value": "999", "include": False},
]


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgresql", marks=pytest.mark.postgres),
    ]
)
def persona_db_backend(request):
    """Run parity checks against both SQLite and RLS-enforced PostgreSQL."""
    if request.param == "postgresql":
        return request.getfixturevalue("pg_restricted_backend")
    return None


@pytest.fixture(params=["session", "live/sessions"], ids=["rest", "live"])
def stored_session(request, persona_db_backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Read the real row created by each HTTP entry point through both stream and catalog helpers."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    db = CharactersRAGDB(
        str(tmp_path / "persona.db"),
        client_id="1",
        owner_user_id="1",
        backend=persona_db_backend,
    )
    manager = session_manager.SessionManager()
    monkeypatch.setattr(session_manager, "get_session_manager", lambda: manager)
    monkeypatch.setattr(feature_flags, "is_persona_enabled", lambda: True)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(rest.router, prefix="/persona")
    app.dependency_overrides[check_rate_limit] = lambda: None
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(
        id=1, username="persona-owner", email=None, is_active=True
    )
    try:
        profile = rest._ensure_default_persona_profile(db, user_id="1")
        db.replace_persona_scope_rules(user_id="1", persona_id=profile["id"], rules=_RULES)
        with TestClient(app) as client:
            response = client.post(f"/persona/{request.param}", json={"persona_id": profile["id"]})
            assert response.status_code == 200, response.text
            payload = response.json()
            sid = payload.get("session", payload)["session_id"]
            row = db.get_persona_session(sid, user_id="1", include_deleted=False)
            yield db, row, payload
    finally:
        if persona_db_backend is None:
            db.close_all_connections()
        else:
            db.close_connection()


@pytest.mark.integration
def test_catalog_and_stream_use_the_materialized_scope_and_preferences(stored_session) -> None:
    db, row, payload = stored_session
    sid = row["id"]
    snapshot = row["scope_snapshot"]
    audit = snapshot["audit"]
    if "scope_audit" in payload:
        assert payload["scope_audit"] == audit
    assert (audit["source_rule_count"], audit["include_rule_count"], audit["exclude_rule_count"]) == (3, 2, 1)
    assert (audit["explicit_id_rule_count"], audit["selector_rule_count"]) == (1, 1)
    assert snapshot["materialized_scope"] == {
        "explicit_ids": {"conversation_id": ["conv-a"]},
        "selectors": {"media_tag": ["science"]},
    }
    # Legacy snapshots can retain only the audit ID.
    snapshot.pop("scope_snapshot_id")
    persisted = {**row["preferences"], "memory_top_k": "7", "use_companion_context": "off"}
    assert db.update_persona_session(
        session_id=sid, user_id="1", update_data={"scope_snapshot_json": snapshot, "preferences_json": persisted}
    )
    stored = db.get_persona_session(sid, user_id="1", include_deleted=False)
    context = rest._load_persona_policy_rules_for_session(db, session_id=sid, user_id="1")
    for project in (rest._persona_session_summary_from_db, rest._persona_session_detail_from_db):
        catalog = project(stored)
        assert catalog.scope_snapshot_id == context["scope_snapshot_id"] == audit["scope_snapshot_id"]
        assert catalog.scope_audit == audit
    assert context["policy_rules"] == sorted(
        normalize_policy_rules(core.DEFAULT_PERSONA_POLICY_RULES), key=lambda rule: rule["rule_name"]
    )
    for sync in (
        stream._get_session_preferences_with_activity_surface,
        core.get_session_preferences_with_activity_surface,
    ):
        runtime = Mock()
        runtime.get_preferences.return_value = {
            "memory_top_k": 2,
            "companion_activity_surface": "companion.conversation",
            "runtime_only": True,
        }
        runtime.update_preferences.side_effect = lambda **kw: kw["preferences"]
        preferences, surface = sync(
            session_manager=runtime,
            session_id=sid,
            user_id="1",
            persisted_preferences=persisted,
            persisted_activity_surface=stored["activity_surface"],
        )
        assert surface == "companion.conversation"
        assert preferences["memory_top_k"] == 7
        assert preferences["use_companion_context"] is False
        assert preferences["runtime_only"] is True
        assert "persona_live_control" not in preferences


@pytest.mark.unit
def test_bootstrap_rereads_after_conflict_and_seeds_only_empty_default() -> None:
    db = Mock()
    profile = {"id": core.DEFAULT_PERSONA_ID}
    db.get_persona_profile.side_effect = [None, profile, profile]
    db.create_persona_profile.side_effect = ConflictError("raced")
    db.list_persona_policy_rules.side_effect = [[], [{"rule_name": "custom"}]]
    assert rest._ensure_default_persona_profile(db, user_id="1") == profile
    assert core.ensure_default_persona_profile(db, user_id="1") == profile
    db.replace_persona_policy_rules.assert_called_once_with(
        persona_id=profile["id"], user_id="1", rules=core.DEFAULT_PERSONA_POLICY_RULES
    )


@pytest.mark.unit
def test_unresolved_default_never_seeds_an_unrelated_profile() -> None:
    db = Mock()
    db.get_persona_profile.return_value = None
    db.list_persona_profiles.side_effect = [[], [{"id": "alternate"}]]
    with pytest.raises(ConflictError):
        rest._ensure_default_persona_profile(db, user_id="1")
    assert rest._ensure_default_persona_profile(db, user_id="1") == {"id": "alternate"}
    db.replace_persona_policy_rules.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("sync", "logged"),
    [
        (stream._get_session_preferences_with_activity_surface, False),
        (core.get_session_preferences_with_activity_surface, True),
    ],
)
def test_failed_runtime_preference_sync_preserves_surface_logging(monkeypatch, sync, logged) -> None:
    debug = Mock()
    monkeypatch.setattr(core.logger, "debug", debug)
    manager = Mock()
    manager.get_preferences.return_value = {"use_memory_context": True}
    manager.update_preferences.side_effect = RuntimeError("offline")
    preferences, surface = sync(
        session_manager=manager,
        user_id="1",
        session_id="session",
        persisted_preferences={"use_memory_context": "false"},
        persisted_activity_surface="companion.conversation",
    )
    assert preferences == {"use_memory_context": False, "companion_activity_surface": surface}
    assert debug.called is logged


@pytest.mark.unit
def test_setting_adapters_preserve_config_fallback_and_patch_hooks(monkeypatch) -> None:
    monkeypatch.setattr(config, "settings", SimpleNamespace(PERSONA_MEMORY_TOP_K=8))
    invalid = {"memory_top_k": "bad"}
    # core reads attribute-style settings via getattr, whereas live_stream_helpers expects mapping .get().
    assert core.normalize_persisted_persona_session_preferences(invalid)["memory_top_k"] == 8
    assert stream._normalize_persisted_persona_session_preferences(invalid)["memory_top_k"] == 3
    monkeypatch.setattr(stream, "_get_persona_memory_top_k", lambda: 6)
    assert rest._default_persisted_persona_session_preferences({})["memory_top_k"] == 6
    assert rest._merge_persisted_persona_session_preferences({"memory_top_k": 1}, invalid)["memory_top_k"] == 6


@pytest.mark.unit
@pytest.mark.parametrize(
    ("core_name", "invoke"),
    [
        ("build_scope_snapshot", lambda: rest._build_scope_snapshot(_RULES)),
        (
            "normalize_persisted_persona_session_preferences",
            lambda: stream._normalize_persisted_persona_session_preferences({"memory_top_k": 4}),
        ),
    ],
)
def test_legacy_adapters_use_the_core_builders(monkeypatch, core_name: str, invoke) -> None:
    """A future core fix should reach the existing private entry points too."""
    wrapped = Mock(wraps=getattr(core, core_name))
    monkeypatch.setattr(core, core_name, wrapped)
    invoke()
    wrapped.assert_called_once()
    assert rest._DEFAULT_PERSONA_POLICY_RULES is core.DEFAULT_PERSONA_POLICY_RULES
    assert stream._PERSONA_RUNTIME_MODES is core.PERSONA_RUNTIME_MODES
