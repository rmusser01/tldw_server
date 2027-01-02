"""Horizon 3.0 TDD tests: real-DB workspace instructions, PG forced RLS, and ADR-050 ACP close fence."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_endpoints
from tldw_Server_API.app.api.v1.endpoints.workspaces import get_workspace_instructions
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import build_chacha_rls_sql


@pytest.mark.asyncio
async def test_workspace_instructions_reads_real_chacha_project_root_columns(tmp_path: Path) -> None:
    """Real workspace_project_roots rows expose backend/absolute_root, not synthetic kind/host_path."""
    project_dir = tmp_path / "repo"
    project_dir.mkdir()
    (project_dir / "AGENTS.md").write_text("# Real Workspace Rules\nAlways test real DB rows.\n", encoding="utf-8")

    db_path = tmp_path / "chacha.db"
    db = CharactersRAGDB(str(db_path), client_id="user-1")
    try:
        ws = db.workspace_store.upsert_workspace("ws-h3-repo", "Horizon 3 Repo")
        ws_id = ws["id"]
        db.workspace_store.upsert_workspace_primary_root(
            ws_id,
            {
                "root_id": "root-h3-1",
                "backend": "host_local",
                "absolute_root": str(project_dir),
                "display_name": "Repo Root",
                "root_state": "ready",
            },
        )
        result = await get_workspace_instructions(
            workspace_id=ws_id,
            db=db,
            current_user=SimpleNamespace(id=1, username="tester"),
        )
    finally:
        db.close_connection()

    assert result["authority"] == "workspace_primary_root"
    assert result["root_kind"] == "host_local"
    assert Path(result["root_path"]).resolve() == project_dir.resolve()
    assert len(result["items"]) == 1
    assert result["items"][0]["filename"] == "AGENTS.md"
    assert "Always test real DB rows." in result["items"][0]["excerpt"]


def test_pg_rls_covers_all_workspace_execution_tables() -> None:
    """All five workspace root/operation/runtime/inventory tables must have forced PG RLS policies."""
    sql = " ".join("\n".join(build_chacha_rls_sql()).split())
    expected_tables = (
        "workspace_project_roots",
        "workspace_operations",
        "workspace_runtime_bindings",
        "workspace_file_inventory_scans",
        "workspace_file_inventory_items",
    )
    for table in expected_tables:
        assert f"to_regclass('{table}')" in sql, f"Missing to_regclass guard for {table}"
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY" in sql or (
            f"ALTER TABLE IF EXISTS {table} ENABLE ROW LEVEL SECURITY" in sql
        ), f"Missing ENABLE RLS for {table}"
        assert f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY" in sql or (
            f"ALTER TABLE IF EXISTS {table} FORCE ROW LEVEL SECURITY" in sql
        ), f"Missing FORCE RLS for {table}"
        assert f"CREATE POLICY {table}_tenant_isolation ON {table}" in sql, f"Missing policy for {table}"


@pytest.mark.asyncio
async def test_acp_session_new_rejects_closing_workspace_per_adr_050(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ACP session creation bound to a closing workspace (native_chat_admission_closed=1) must fail closed with 409."""
    db = CharactersRAGDB(str(tmp_path / "chacha_close.db"), client_id="1")
    try:
        ws = db.workspace_store.upsert_workspace("ws-h3-closing", "Closing WS")
        ws_id = ws["id"]
        with db.transaction() as conn:
            conn.execute(
                "UPDATE workspaces SET native_chat_admission_closed = 1 WHERE id = ?",
                (ws_id,),
            )

        from tldw_Server_API.app.core.Agent_Client_Protocol import config as acp_config
        from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client as acp_runner_mod
        from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
        from tldw_Server_API.app.services import admin_acp_sessions_service

        fake_store = SimpleNamespace(check_session_quota=AsyncMock(return_value=None))
        monkeypatch.setattr(admin_acp_sessions_service, "_store", fake_store)
        monkeypatch.setattr(
            chacha_db_provider,
            "create_and_prepare_chacha_db",
            lambda **_kw: db,
        )
        runner_mock = AsyncMock()
        runner_mock.is_running = True
        monkeypatch.setattr(acp_config, "load_acp_sandbox_config", lambda: SimpleNamespace(enabled=False))
        monkeypatch.setattr(acp_runner_mod, "_runner_client", runner_mock)

        payload = acp_endpoints.ACPSessionNewRequest(
            cwd=str(tmp_path),
            workspace_id=ws_id,
        )
        with pytest.raises(HTTPException) as exc_info:
            await acp_endpoints.acp_session_new(
                payload=payload,
                user=SimpleNamespace(id=1, username="tester"),
                runner_factory=acp_runner_mod.get_runner_client,
            )

        assert exc_info.value.status_code == 409
        detail = exc_info.value.detail
        assert isinstance(detail, dict)
        assert detail.get("code") == "workspace_closing"
        runner_mock.create_session.assert_not_called()
    finally:
        db.close_connection()
