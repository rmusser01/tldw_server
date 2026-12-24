"""Owner isolation, retry and pagination at the evaluation cleanup entry points."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chromadb.errors import InternalError, NotFoundError

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_rag_pipeline as routes
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.services import startup_cleanup_workers as worker


class OwnerVectors:
    def __init__(self, existing, failing=()):
        self.existing = set(existing)
        self.failing = set(failing)
        self.closed = 0

    async def initialize(self):
        pass

    async def delete_collection(self, name):
        if name in self.failing:
            raise InternalError("temporary vector store outage")
        if name not in self.existing:
            raise NotFoundError("collection is already absent")
        self.existing.remove(name)

    async def close(self):
        self.closed += 1


@pytest.mark.asyncio
async def test_manual_cleanup_reconciles_interrupted_delete_and_retries_transient(tmp_path, monkeypatch):
    db = EvaluationsDatabase(str(tmp_path / "manual.db"))
    for name in ("interrupted", "outage", "later"):
        db.register_ephemeral_collection(name, ttl_seconds=0)
    vectors = OwnerVectors({"outage", "later"}, failing={"outage"})
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user",
        lambda _owner: SimpleNamespace(db=db),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.vector_stores.create_from_settings_for_user",
        lambda *_: vectors,
    )
    owner = SimpleNamespace(id=7, id_str="7")

    result = await routes.cleanup_ephemeral_collections(current_user=owner)
    assert (result.expired_count, result.deleted_count, result.errors) == (3, 2, ["Collection cleanup failed"])
    assert vectors.closed == 1
    assert db.list_expired_ephemeral_collections() == ["outage"]

    vectors.failing.clear()
    result = await routes.cleanup_ephemeral_collections(current_user=owner)
    assert (result.expired_count, result.deleted_count, result.errors) == (1, 1, None)
    assert vectors.closed == 2


@pytest.fixture
def ephemeral_worker_harness(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    ids = list(range(60, 0, -1))
    pages = []
    visits_by_tick = []
    ticks = []
    stop = asyncio.Event()
    stores = {}
    for owner in (60, 44, 15, 1):
        path = DatabasePaths.get_evaluations_db_path(owner)
        db = EvaluationsDatabase(str(path))
        db.register_ephemeral_collection("shared", ttl_seconds=0 if owner != 44 else 12000)
        db.register_ephemeral_collection("live", ttl_seconds=12000)
        if owner == 60:
            db.register_ephemeral_collection("already-absent", ttl_seconds=0)
            db.register_ephemeral_collection("outage", ttl_seconds=0)
        stores[str(owner)] = OwnerVectors({"shared", "live", "outage"}, failing={"outage"})
    # An unreadable owner's registry must not stop its peers or the next page.
    DatabasePaths.get_evaluations_db_path(59).write_bytes(b"broken sqlite file")

    async def owner_page(*, after_id, limit):
        pages.append((after_id, limit))
        return [{"id": i} for i in ids if after_id is None or i < after_id][:limit]

    repo = SimpleNamespace(list_owner_ids_page=owner_page, list_users_for_semantic_health_sweep=owner_page)
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=repo))

    def adapter(_settings, owner):
        visits_by_tick.append(owner)
        return stores[owner]

    async def finish_tick(_event, _delay):
        ticks.append(list(visits_by_tick))
        visits_by_tick.clear()
        if (len(ticks) > 1 and "1" in ticks[-1]) or len(ticks) >= 10:
            stop.set()

    monkeypatch.setattr(worker, "_create_vector_store_adapter", adapter)
    monkeypatch.setattr(worker, "_sleep_or_stop", finish_tick)
    return SimpleNamespace(tmp_path=tmp_path, ids=ids, pages=pages, ticks=ticks, stop=stop, stores=stores)


@pytest.mark.asyncio
async def test_worker_pages_owners_and_preserves_live_collections(ephemeral_worker_harness):
    h = ephemeral_worker_harness
    await worker._run_ephemeral_cleanup_loop(
        {"AUTH_MODE": "multi_user", "SINGLE_USER_FIXED_ID": "1", "EPHEMERAL_CLEANUP_INTERVAL_SEC": 1},
        stop_event=h.stop,
    )
    assert len(h.pages) == len(h.ticks) >= 2
    assert h.pages[0][0] is None and h.pages[1][0] == 61 - h.pages[0][1]
    assert all(0 < limit < len(h.ids) for _, limit in h.pages)
    assert all("live" in vectors.existing for vectors in h.stores.values())
    assert [owner for owner in ("60", "44", "15", "1") if "shared" in h.stores[owner].existing] == ["44"]
    assert all(h.stores[owner].closed >= 1 for owner in ("60", "15", "1"))
    assert h.stores["44"].closed == 0
    assert EvaluationsDatabase(str(DatabasePaths.get_evaluations_db_path(60))).list_expired_ephemeral_collections() == [
        "outage"
    ]
    assert not (h.tmp_path / "58").exists()


def test_sqlite_duplicate_registration_preserves_live_metadata(tmp_path):
    db = EvaluationsDatabase(str(tmp_path / "registry.db"))
    db.register_ephemeral_collection("shared", ttl_seconds=3600, run_id="first", namespace="a")
    with db.get_connection() as conn:
        conn.execute("UPDATE ephemeral_collections SET created_at='2026-01-01 01:02:03'")
        conn.commit()
    db.register_ephemeral_collection("shared", ttl_seconds=1, run_id="second", namespace="b")
    with db.get_connection() as conn:
        first = conn.execute("SELECT run_id, namespace, ttl_seconds, created_at FROM ephemeral_collections").fetchone()
    assert tuple(first) == ("first", "a", 3600, "2026-01-01 01:02:03")
    assert db.mark_ephemeral_deleted("shared")
    db.register_ephemeral_collection("shared", ttl_seconds=0, run_id="second", namespace="b")
    assert db.list_expired_ephemeral_collections() == ["shared"]
    with db.get_connection() as conn:
        second = conn.execute("SELECT run_id, namespace FROM ephemeral_collections").fetchone()
    assert tuple(second) == ("second", "b")


def _start_pipeline_runs(db: EvaluationsDatabase, owner: str, spec: dict, *run_ids: str) -> None:
    """Give direct pipeline calls the running rows created by the normal entry point."""
    evaluation = db.create_evaluation(
        name="Collection cleanup",
        eval_type="model_graded",
        eval_spec={"sub_type": "rag_pipeline", **spec},
        created_by=owner,
    )
    for run_id in run_ids:
        db.create_run(evaluation, run_id=run_id)
        assert db.update_run_status(run_id, "running")


@pytest.mark.asyncio
async def test_stale_cleanup_cannot_delete_a_later_build_of_same_namespace(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations.ephemeral_cleanup import delete_ephemeral_collection
    from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner

    runner = EvaluationRunner(str(tmp_path / "attempts.db"))
    owner = "00000000-0000-4000-8000-000000000001"
    vectors = OwnerVectors(set())
    built = []

    async def build(*, collection_name, **kwargs):
        built.append(collection_name)
        vectors.existing.add(collection_name)
        return {"total_chunks": 1}

    monkeypatch.setattr(runner, "_build_ephemeral_index", build)
    namespace = "same-logical-namespace-" * 15
    spec = {"rag_pipeline": {"index_namespace": namespace, "custom_metrics": False}}

    _start_pipeline_runs(runner.db, owner, spec, "first", "second")

    async def run(run_id):
        result, _ = await runner._execute_rag_pipeline_run(
            run_id=run_id, samples=[], eval_spec=spec, eval_config={}, run_user_id=owner
        )
        return result["by_config"][0]

    first = await run("first")
    original = built[-1]
    with runner.db.get_connection() as conn:
        conn.execute("UPDATE ephemeral_collections SET ttl_seconds=0 WHERE collection_name=?", (original,))
        conn.commit()
    pending = runner.db.list_expired_ephemeral_collections()
    assert pending == [original]
    await delete_ephemeral_collection(runner.db, vectors, original, user_id=owner)
    retry = await run("first")
    later = await run("second")
    await delete_ephemeral_collection(runner.db, vectors, pending[0], user_id=owner)
    assert len(set(built)) == 3
    assert vectors.existing == set(built[1:])
    for result, name in zip((first, retry, later), built, strict=True):
        assert (result["config_id"], result["collection_name"]) == ("cfg_001", name)
        assert len(f"vs_u{owner}_{name}".encode("ascii")) <= 63
    with runner.db.get_connection() as conn:
        rows = conn.execute(
            "SELECT collection_name, run_id, namespace FROM ephemeral_collections WHERE deleted_at IS NULL"
        ).fetchall()
    assert {tuple(row) for row in rows} == {(built[1], "first", namespace), (built[2], "second", namespace)}


@pytest.mark.asyncio
async def test_runner_immediate_cleanup_closes_vector_adapter_even_on_delete_error(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner

    runner = EvaluationRunner(str(tmp_path / "cleanup_close.db"))
    vectors = OwnerVectors(set())

    async def build(*, collection_name, **kwargs):
        vectors.existing.add(collection_name)
        vectors.failing.add(collection_name)
        return {"total_chunks": 1}

    monkeypatch.setattr(runner, "_build_ephemeral_index", build)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.eval_runner.create_from_settings_for_user",
        lambda *_: vectors,
    )
    spec = {
        "rag_pipeline": {
            "index_namespace": "close-on-error",
            "cleanup_collections": True,
            "custom_metrics": False,
        }
    }

    _start_pipeline_runs(runner.db, "7", spec, "close-check")
    await runner._execute_rag_pipeline_run(
        run_id="close-check", samples=[], eval_spec=spec, eval_config={}, run_user_id="7"
    )
    assert vectors.closed == 1


def test_owned_ephemeral_collections_rls_policy_is_installed_with_postgres_schema():
    from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import (
        build_owned_ephemeral_collections_rls_sql,
    )

    statements = build_owned_ephemeral_collections_rls_sql()
    policy_sql = " ".join("\n".join(statements).split())
    assert "ALTER TABLE owned_ephemeral_collections ENABLE ROW LEVEL SECURITY;" in policy_sql
    assert "ALTER TABLE owned_ephemeral_collections FORCE ROW LEVEL SECURITY;" in policy_sql
    assert (
        "USING (user_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text))"
        in policy_sql
    )
    assert (
        "WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text))"
        in policy_sql
    )

    captured: list[str] = []
    fake_backend = SimpleNamespace(create_tables=lambda schema, connection=None: captured.append(schema))
    EvaluationsDatabase.create_postgres_schema(fake_backend, connection=object())
    assert len(captured) == 1
    assert all(stmt in captured[0] for stmt in statements)


@pytest.mark.integration
def test_shared_postgres_registry_scopes_names_and_proven_legacy_rows(pg_eval_params):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(
            backend_type=BackendType.POSTGRESQL,
            pg_host=pg_eval_params["host"],
            pg_port=pg_eval_params["port"],
            pg_database=pg_eval_params["database"],
            pg_user=pg_eval_params["user"],
            pg_password=pg_eval_params.get("password"),
        )
    )
    db = EvaluationsDatabase(":memory:", backend=backend)
    eval_id = db.create_evaluation(
        name="original owner", eval_type="model_graded", eval_spec={"sub_type": "rag_pipeline"}, created_by="2"
    )
    db.create_run(run_id="old-run", eval_id=eval_id, target_model="fixture")
    db.store_run_results(
        "old-run",
        {
            "by_config": [],
            "provenance": {"evaluation_id": eval_id, "evaluation_type": "model_graded"},
        },
    )
    db.create_run(run_id="pre-owner-run", eval_id=eval_id, target_model="fixture")
    db.store_run_results("pre-owner-run", {"by_config": []})
    with db.get_connection() as conn:
        conn.execute(
            "INSERT INTO ephemeral_collections(collection_name, run_id, ttl_seconds) VALUES (?, ?, 0)",
            ("legacy", "old-run"),
        )
        conn.execute(
            "INSERT INTO ephemeral_collections(collection_name, ttl_seconds) VALUES (?, 0)", ("unknown-owner",)
        )
        conn.execute(
            "INSERT INTO ephemeral_collections(collection_name, run_id, ttl_seconds) VALUES (?, ?, 0)",
            ("unproven-template", "pre-owner-run"),
        )
        conn.commit()
    db.register_ephemeral_collection("shared", ttl_seconds=0, user_id="2")
    db.register_ephemeral_collection("shared", ttl_seconds=3600, user_id="3")
    db.register_ephemeral_collection("legacy", ttl_seconds=3600, user_id="2")
    assert set(db.list_expired_ephemeral_collections(user_id="2")) == {"legacy", "shared"}
    assert db.list_expired_ephemeral_collections(user_id="3") == []
    assert not db.mark_ephemeral_deleted("unproven-template", user_id="2")
    assert not db.mark_ephemeral_deleted("legacy", user_id="3")
    assert db.mark_ephemeral_deleted("legacy", user_id="2")
    assert db.mark_ephemeral_deleted("shared", user_id="2")
    db.register_ephemeral_collection("shared", ttl_seconds=0, user_id="3")
    assert db.list_expired_ephemeral_collections(user_id="3") == []
    assert db.mark_ephemeral_deleted("shared", user_id="3")
    db.register_ephemeral_collection("shared", ttl_seconds=0, user_id="3")
    assert db.list_expired_ephemeral_collections(user_id="3") == ["shared"]
    with db.get_connection() as conn:
        assert (
            conn.execute(
                "SELECT deleted_at FROM ephemeral_collections WHERE collection_name='unknown-owner'"
            ).fetchone()["deleted_at"]
            is None
        )
