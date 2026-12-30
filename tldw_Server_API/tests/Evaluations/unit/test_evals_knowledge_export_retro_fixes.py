"""Regression tests for Evals CLI Health, MCP Knowledge/Media, Scheduled Tasks Control Plane, and Export Streaming retro fixes (TASK-17911)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from click.testing import CliRunner
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import privileges as privileges_ep
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import (
    _PSYCOPG_DRIVER_EXCEPTIONS,
    PostgreSQLConnectionPool,
)
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    get_unvectorized_anchor_indices_for_offsets,
)
from tldw_Server_API.app.core.MCP_unified.modules.implementations.knowledge_module import (
    _MAX_KNOWLEDGE_OFFSET,
    _MAX_PAGES_PER_SOURCE,
    KnowledgeModule,
    _iso_to_dt,
)
from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule
from tldw_Server_API.app.core.PrivilegeMaps.snapshots import PrivilegeSnapshotStore, _reject_json_constant
from tldw_Server_API.app.services import scheduled_tasks_control_plane_service as stcp
from tldw_Server_API.cli.commands import health as evals_health
from tldw_Server_API.cli.commands import testing as evals_testing

pytestmark = pytest.mark.unit


# --- #5312: Evals CLI health checks & provider timeout classification ---


def test_evals_cli_audit_health_does_not_create_missing_db_and_504_maps_to_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_audit = tmp_path / "does_not_exist" / "audit.db"
    res = asyncio.run(evals_health._audit_health({"security": {"audit": {"db_path": str(missing_audit)}}}))
    assert res["status"] == "error"
    assert not missing_audit.exists()
    assert not missing_audit.parent.exists()

    # _configuration_health and CLI health check must not create missing parent directories.
    missing_db = tmp_path / "uncreated_dir" / "evals.db"
    cfg_res = evals_health._configuration_health({"database": {"path": str(missing_db)}})
    assert cfg_res["status"] == "ok"
    assert not missing_db.parent.exists()

    from tldw_Server_API.cli.evals_cli import main as evals_main

    cli_missing_db = tmp_path / "cli_uncreated_dir" / "evals.db"
    isolated_cfg = tmp_path / "evals_cfg.yaml"
    isolated_cfg.write_text(
        f"security:\n  audit:\n    db_path: {missing_audit}\n",
        encoding="utf-8",
    )
    cli_res = CliRunner().invoke(
        evals_main,
        [
            "--config",
            str(isolated_cfg),
            "--db-path",
            str(cli_missing_db),
            "health",
            "check",
            "--format",
            "json",
        ],
    )
    assert cli_res.exit_code == 1
    assert not cli_missing_db.parent.exists()
    assert not missing_audit.exists()

    # HTTP 504 from admin_llm_providers_service.test_provider classifies as TIMEOUT.
    async def _raise_504(*_a: Any, **_kw: Any) -> Any:
        raise HTTPException(status_code=504, detail="Provider test call timed out")

    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_llm_providers_service.test_provider",
        _raise_504,
    )
    rows = asyncio.run(evals_testing._probe_providers(["openai"], timeout=0.5))
    assert rows == [{"Provider": "openai", "Status": "TIMEOUT"}]


# --- #5270: knowledge_module bounded offset/pages & native PG datetime handling ---


def test_knowledge_module_bounds_offset_and_pages_and_accepts_native_datetime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = object.__new__(KnowledgeModule)
    with pytest.raises(ValueError, match="offset must be"):
        mod.validate_tool_arguments("knowledge.search", {"query": "test", "offset": _MAX_KNOWLEDGE_OFFSET + 1})

    # Native PG datetime (naive and tz-aware) works in _iso_to_dt.
    naive = datetime(2026, 3, 1, 12, 0, 0)
    aware = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert _iso_to_dt(naive) == aware
    assert _iso_to_dt(aware) == aware

    # Empty advancing cursor or infinite has_more terminates cleanly within _MAX_PAGES_PER_SOURCE.
    calls = 0

    async def _empty_advancing(_tool: str, args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"results": [], "has_more": True, "next_offset": args["offset"] + 100}

    monkeypatch.setattr(mod, "_call_tool", _empty_advancing)
    out = asyncio.run(
        mod._merge_pages(
            requests={"notes": {"query": "x"}},
            context=None,
            scope={},
            order_by="relevance",
            offset=0,
            limit=10,
        )
    )
    assert out["results"] == []
    assert calls == 1

    # Deny-all scope with infinite full pages stops at _MAX_PAGES_PER_SOURCE.
    calls2 = 0

    async def _infinite_pages(_tool: str, args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        nonlocal calls2
        calls2 += 1
        off = args["offset"]
        return {
            "results": [{"source": "notes", "id": f"n{off}", "uri": f"notes://n{off}", "score": 1.0}],
            "has_more": True,
            "next_offset": off + 100,
        }

    monkeypatch.setattr(mod, "_call_tool", _infinite_pages)
    out2 = asyncio.run(
        mod._merge_pages(
            requests={"notes": {"query": "x"}},
            context=None,
            scope={"note_id": frozenset()},
            order_by="relevance",
            offset=0,
            limit=10,
        )
    )
    assert out2["results"] == []
    assert calls2 == _MAX_PAGES_PER_SOURCE


# --- #5160: Privilege snapshot export NaN rejection, pre-200 serialization, schema ensure, PG version cache ---


def test_privilege_snapshot_export_rejects_nan_and_serializes_header_before_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _decode_detail_json skips NaN/Infinity; _encode_detail_item produces strict RFC-8259 JSON.
    assert PrivilegeSnapshotStore._decode_detail_json('{"score": NaN}') is None
    assert PrivilegeSnapshotStore._decode_detail_json('{"score": Infinity}') is None
    encoded = PrivilegeSnapshotStore._encode_detail_item({"score": float("nan")})
    assert json.loads(encoded, parse_constant=_reject_json_constant) == {"score": "nan"}

    # Header JSON serialization runs before StreamingResponse is returned, so bad header summary fails before HTTP 200.
    class _BadHeaderStore:
        async def prepare_export(self, *, snapshot_id: str) -> dict[str, Any]:
            return {
                "snapshot_id": snapshot_id,
                "catalog_version": "1",
                "generated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "generated_by": "admin",
                "target_scope": "users",
                "org_id": None,
                "team_id": None,
                "summary": {"bad": float("nan")},
                "total_items": 0,
                "etag": 'W/"s-v0"',
            }

    with pytest.raises(ValueError):
        asyncio.run(
            privileges_ep.export_privilege_snapshot_json(
                snapshot_id="s1",
                principal=cast(Any, SimpleNamespace()),
                store=cast(Any, _BadHeaderStore()),
            )
        )

    # iter_export_details calls _ensure_schema(pool) and _export_count caches server_version_num.
    calls: list[str] = []

    class _FakePGPool:
        pool = object()

        async def fetchval(self, sql: str, params: Any = None) -> Any:
            calls.append(sql.strip())
            if "server_version_num" in sql:
                return "160004"
            return 3

        async def fetchall(self, _sql: str, _params: Any = None) -> list[dict[str, Any]]:
            return []

    store = PrivilegeSnapshotStore(pool=cast(Any, _FakePGPool()))
    ensured = {"count": 0}

    async def _fake_ensure(_pool: Any) -> None:
        ensured["count"] += 1

    monkeypatch.setattr(store, "_ensure_schema", _fake_ensure)
    async def _drain() -> list[Any]:
        return [item async for item in store.iter_export_details(snapshot_id="s1")]

    assert asyncio.run(_drain()) == []
    assert ensured["count"] == 1
    assert asyncio.run(store._export_count("s1")) == 3
    assert asyncio.run(store._export_count("s1")) == 3
    assert sum(1 for q in calls if "server_version_num" in q) == 1


# --- #5158: ScheduledTasksControlPlaneService page cap, page-0 drift prefix preservation, PG pool checkout ---


def test_scheduled_tasks_control_plane_preserves_prefix_on_drift_bounds_pages_and_wraps_pg_checkout() -> None:
    items: list[Any] = []

    def _drift_fetch(offset: int) -> tuple[list[dict[str, str]], int]:
        # Page 0 concurrent insert: COUNT(*)=1, SELECT returns 2 rows.
        return [{"id": "a"}, {"id": "b"}], 1

    complete = stcp._append_task_pages(
        items,
        cast(Any, _drift_fetch),
        lambda row: cast(Any, SimpleNamespace(id=row["id"])),
    )
    assert complete is False
    assert [t.id for t in items] == ["a", "b"]

    # Bounded page ceiling stops runaway pagination cleanly.
    page_calls = 0

    def _huge_fetch(offset: int) -> tuple[list[dict[str, str]], int]:
        nonlocal page_calls
        page_calls += 1
        return [{"id": f"item-{offset}"}], 100_000

    items2: list[Any] = []
    complete2 = stcp._append_task_pages(
        items2,
        cast(Any, _huge_fetch),
        lambda row: cast(Any, SimpleNamespace(id=row["id"])),
    )
    assert complete2 is False
    assert page_calls == stcp._MAX_SOURCE_PAGES

    # PostgreSQLConnectionPool.get_connection wraps timeout=None driver errors into DatabaseError.
    driver_exc = _PSYCOPG_DRIVER_EXCEPTIONS[0]("pool exhausted")

    class _FakePool(PostgreSQLConnectionPool):
        @property
        def _closed(self) -> bool:
            return False

    pool = object.__new__(_FakePool)
    pool._pool = cast(Any, SimpleNamespace(getconn=lambda **_kw: (_ for _ in ()).throw(driver_exc)))
    with pytest.raises(DatabaseError, match="PostgreSQL checkout unavailable"):
        pool.get_connection(timeout=None)


# --- #5148: MCP media_module sibling_window=None / negative bounds & media_db anchor handle/tuple rows ---


def test_media_module_window_bounds_and_anchor_helper_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    # Negative radius/budget/anchor must not invert bounds or crash.
    assert MediaModule._chunk_window_bounds(anchor=5, radius=-3, budget=None, chars_per_token=4, length_at=lambda _: 10) == (5, 5)
    assert MediaModule._chunk_window_bounds(anchor=5, radius=3, budget=-100, chars_per_token=4, length_at=lambda _: 10) == (2, 8)

    mod = object.__new__(MediaModule)
    assert mod._stored_chunk_window(cast(Any, None), media_id=1, anchor=-5, radius=2, budget=None, chars_per_token=4) is None

    # _media_get_normalized_sync tolerates explicit sibling_window=None, negative sibling_window, and negative max_tokens.
    monkeypatch.setattr(mod, "_assert_media_scope_allowed", lambda *_a, **_kw: None)
    monkeypatch.setattr(mod, "_open_media_db", lambda _ctx: SimpleNamespace())
    monkeypatch.setattr(mod, "_assert_media_access", lambda *_a, **_kw: None)
    monkeypatch.setattr(mod, "_get_latest_description", lambda *_a, **_kw: None)
    long_content = "Alpha beta gamma delta " * 40
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module.get_media_by_id",
        lambda *_a, **_kw: {"id": 1, "title": "Doc", "content": long_content},
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module.has_unvectorized_chunks",
        lambda *_a, **_kw: False,
    )
    res_none_sw = mod._media_get_normalized_sync(
        1, retrieval={"mode": "chunk_with_siblings", "sibling_window": None}
    )
    assert "Alpha" in res_none_sw["content"]
    res_neg_sw = mod._media_get_normalized_sync(
        1, retrieval={"mode": "chunk_with_siblings", "sibling_window": -3}
    )
    assert "Alpha" in res_neg_sw["content"]
    res_neg_auto = mod._media_get_normalized_sync(
        1, retrieval={"mode": "auto", "max_tokens": -10}
    )
    assert res_neg_auto["content"] == res_neg_auto["meta"]["snippet"]
    assert len(res_neg_auto["content"]) < len(long_content)
    assert res_neg_auto["meta"]["loc"] is None

    # Invalid DB handle raises TypeError instead of returning {}.
    with pytest.raises(TypeError, match="Media DB read contract"):
        get_unvectorized_anchor_indices_for_offsets(cast(Any, object()), [(1, 10)])

    # Positional tuple rows are supported alongside dict rows.
    class _TupleDB:
        backend_type = SimpleNamespace(value="sqlite")
        client_id = "c1"
        db_path_str = ":memory:"

        def execute_query(self, _sql: str, _params: Any = None) -> Any:
            return SimpleNamespace(fetchall=lambda: [(7, 120, 4)])

        def transaction(self) -> Any:
            return None

        def _fetchall_with_connection(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def _fetchone_with_connection(self, *_a: Any, **_kw: Any) -> Any:
            return None

        def _execute_with_connection(self, *_a: Any, **_kw: Any) -> Any:
            return None

        def _get_current_utc_timestamp_str(self) -> str:
            return "2026-01-01T00:00:00Z"

        def _log_sync_event(self, *_a: Any, **_kw: Any) -> None:
            return None

    res = get_unvectorized_anchor_indices_for_offsets(cast(Any, _TupleDB()), [(7, 120)])
    assert res == {(7, 120): 4}
