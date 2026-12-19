"""Exercise grant selection under unrelated traffic and overlapping lifetimes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mcp_unified.policy_grants import InMemoryPolicyGrantStore, PolicyGrant, memory, sqlite
from mcp_unified.policy_grants.sqlite import SQLitePolicyGrantStore
from sqlalchemy import event
from sqlalchemy.schema import DropIndex

SUBJECT = {"profile_id": "review", "grant_type": "approval", "subject_type": "domain", "value": "example.org"}


def test_memory_lookup_checks_only_matching_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryPolicyGrantStore()
    for i in range(1024):
        store.create_grant(**SUBJECT, session_id=str(i), ttl_seconds=900)
        store.create_grant(**{**SUBJECT, "value": f"{i}.example.org"}, ttl_seconds=900)
    fallback = store.create_grant(**SUBJECT, ttl_seconds=900)
    chosen = store.create_grant(**SUBJECT, session_id="mine", ttl_seconds=900)
    examined = []
    active = PolicyGrant.is_active

    def counted(grant: PolicyGrant, now: float) -> bool:
        examined.append(grant.grant_id)
        return active(grant, now)

    monkeypatch.setattr(PolicyGrant, "is_active", counted)
    assert store.find_active_grant(**SUBJECT, session_id="mine") == chosen
    assert store.find_active_grant(**SUBJECT, session_id="absent") == fallback
    assert examined == [chosen.grant_id, fallback.grant_id]


def test_sqlite_lookup_returns_one_indexed_row_even_on_upgraded_stores(tmp_path: Path) -> None:
    path = tmp_path / "grants.db"
    store = SQLitePolicyGrantStore(path)
    try:
        # Recreate the schema that had only the profile/expiry index.
        with store._engine.begin() as connection:
            for index in store._table.indexes:
                if index.name != "idx_mcp_policy_grants_lookup":
                    connection.execute(DropIndex(index))
        for i in range(2048):
            store.create_grant(**SUBJECT, session_id=str(i), ttl_seconds=900)
        fallback = store.create_grant(**SUBJECT, ttl_seconds=900)
        chosen = store.create_grant(**SUBJECT, session_id="mine", ttl_seconds=900)
    finally:
        store.close()

    store = SQLitePolicyGrantStore(path)
    try:
        queries = []

        @event.listens_for(store._engine, "before_cursor_execute")
        def capture(_conn, _cursor, statement, params, _context, _many):
            queries.append((statement, params))

        for session, expected in (("mine", chosen), ("other", fallback), (None, fallback)):
            queries.clear()
            assert store.find_active_grant(**SUBJECT, session_id=session) == expected
            [(statement, params)] = queries
            with store._engine.connect() as conn:
                rows = conn.exec_driver_sql(statement, params).mappings().all()
                plan = conn.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, params)
                steps = [row[3] for row in plan]
            assert len(rows) == 1
            assert rows[0]["grant_id"] == expected.grant_id
            assert any("session_id=?" in step and "value=?" in step for step in steps), steps
            assert not any("SCAN " in step or "TEMP B-TREE" in step for step in steps), steps
    finally:
        store.close()


@pytest.mark.parametrize("backend", ["sqlite", "memory"])
def test_normalized_candidates_survive_renewal_rotation_and_revocation(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(memory, "time", clock)
    monkeypatch.setattr(sqlite, "time", clock)
    store = (
        SQLitePolicyGrantStore(tmp_path / "selection.db")
        if backend == "sqlite"
        else InMemoryPolicyGrantStore(sweep_interval=1, max_sweep_entries=1)
    )
    try:
        base = store.create_grant(**SUBJECT, ttl_seconds=90)
        scoped = {**SUBJECT, "session_id": "mine"}
        first = store.create_grant(**scoped, ttl_seconds=20)
        second = store.create_grant(**scoped, ttl_seconds=10)
        assert store.find_active_grant(**{**scoped, "profile_id": " review ", "value": "EXAMPLE.org"}) == first
        assert store.find_active_grant(**scoped) == first
        assert store.revoke_grant(first.grant_id) == first
        assert store.find_active_grant(**scoped) == second
        now += 10
        assert store.find_active_grant(**scoped) == base
        assert store.revoke_grant(second.grant_id) is None
        renewed = store.create_grant(**scoped, ttl_seconds=5)
        assert store.find_active_grant(**scoped) == renewed
        assert store.find_active_grant(**SUBJECT, session_id="theirs") == base
        assert store.find_active_grant(**SUBJECT) == base
        now += 90
        assert store.find_active_grant(**scoped) is None
        assert store.list_active_grants() == []
        if isinstance(store, InMemoryPolicyGrantStore):
            assert not store._by_scope
    finally:
        if isinstance(store, SQLitePolicyGrantStore):
            store.close()


@given(st.lists(st.sampled_from([None, "", "s1", "s2"]), max_size=25))
def test_session_precedence_is_stable_across_sweeps(sessions: list[str | None]) -> None:
    store = InMemoryPolicyGrantStore(sweep_interval=1, max_sweep_entries=2)
    first = {}
    for session in sessions:
        grant = store.create_grant(**SUBJECT, ttl_seconds=900, session_id=session)
        first.setdefault(session, grant)
    for session in (None, "", "s1", "s2", "absent"):
        assert store.find_active_grant(**SUBJECT, session_id=session) == first.get(session, first.get(None))


def test_failed_index_install_releases_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller cannot close a store that failed during its first upgrade."""
    engine = sqlite.create_engine("sqlite://")
    disposed = []
    event.listen(engine, "engine_disposed", disposed.append)
    monkeypatch.setattr(sqlite, "create_engine", lambda *_args, **_kwargs: engine)

    @event.listens_for(engine, "before_cursor_execute")
    def fail_upgrade(_conn, _cursor, statement, _params, _context, _many):
        if "idx_mcp_policy_grants_scope" in statement:
            raise RuntimeError("index unavailable")

    with pytest.raises(RuntimeError, match="index unavailable"):
        SQLitePolicyGrantStore(tmp_path / "broken.db")
    assert disposed == [engine]
