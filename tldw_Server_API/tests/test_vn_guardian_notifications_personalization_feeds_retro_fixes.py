"""Regression tests for retro Important findings in PRs #5441, #5043, #5188, #5179, and #5145."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.AuthNZ.exceptions import (
    DuplicateUserError,
    RegistrationDisabledError,
    WeakPasswordError,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    AuthorizationDeniedError,
    BackendType,
    DatabaseConfig,
    DatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB, InviteConflict
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Personalization.companion_lifecycle import (
    purge_companion_scope,
    resolve_collections_owner_user_id,
)
from tldw_Server_API.app.core.Personalization.companion_reflection_jobs import run_companion_reflection_job
from tldw_Server_API.app.core.VN_Assets.portability.recovery import (
    discard_import_checkpoint,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# PR #5441: VN cleanup checkpoint_removal, require_delivery, cast_json guest ref
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vn_discard_import_checkpoint_persists_storage_removals_and_checks_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda _uid: tmp_path)

    updates: list[dict[str, Any]] = []
    delivery_checks = 0

    class _Tx:
        def __enter__(self) -> _Tx:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    class _FakeRepo:
        def __init__(self) -> None:
            self.db = SimpleNamespace(transaction=lambda: _Tx())
            self.journal: dict[str, Any] = {
                "id": 7,
                "owner_user_id": 1,
                "target_mode": "create_new",
                "status": "failed",
                "completed_at": None,
                "cleanup_status_json": json.dumps({"status": "pending"}),
                "created_records_json": json.dumps(
                    {
                        "checkpoint_version": 1,
                        "pack_id": 11,
                        "slot_ids": [],
                        "item_ids": [101, 102],
                        "generated_file_ids": [501, 502],
                        "asset_formats": {"101": "png", "102": "png"},
                    }
                ),
            }

        async def run_pack_operation(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        def get_import_journal(self, _import_id: int, *, owner_user_id: int) -> dict[str, Any]:
            assert owner_user_id == 1
            return dict(self.journal)

        def update_import_journal(self, _import_id: int, fields: dict[str, Any], *, owner_user_id: int) -> None:
            assert owner_user_id == 1
            if "cleanup_status" in fields:
                self.journal["cleanup_status_json"] = json.dumps(fields["cleanup_status"])
                updates.append(dict(fields["cleanup_status"]))

        def get_pack(self, _pid: int) -> dict[str, Any]:
            return {"id": 11, "owner_user_id": 1, "primary_character_id": None, "deleted": 1}

        def list_slots(self, _pid: int, *, include_import_staging: bool = False) -> list[Any]:
            return []

        def list_items(self, _pid: int, *, include_import_staging: bool = False) -> list[Any]:
            return []

        def get_item(self, _iid: int) -> None:
            return None

        def get_slot(self, _sid: int) -> None:
            return None

        def soft_delete_pack(self, _pid: int) -> None:
            return None

    calls = 0

    class _FailOnSecondStorage:
        async def discard_vn_import_file(self, **kwargs: Any) -> int:
            nonlocal calls
            calls += 1
            if calls == 1:
                return 501
            raise RuntimeError("transient_storage_outage")

    def _require_delivery() -> None:
        nonlocal delivery_checks
        delivery_checks += 1

    repo = _FakeRepo()
    with pytest.raises(RuntimeError, match="transient_storage_outage"):
        await discard_import_checkpoint(
            repo,  # type: ignore[arg-type]  # minimal fake repo
            import_id=7,
            owner_user_id=1,
            abandoned=False,
            storage=_FailOnSecondStorage(),
            require_delivery=_require_delivery,
        )

    # First file removal must already be checkpointed into journal cleanup_status_json!
    saved = json.loads(repo.journal["cleanup_status_json"])
    assert saved["unregistered_generated_file_ids"] == [501]
    assert delivery_checks >= 2  # claim_cleanup + checkpoint_removal


def test_vn_retire_import_character_preserves_guest_referenced_in_cast_json() -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE vn_asset_packs (id INTEGER PRIMARY KEY, primary_character_id INTEGER, cast_json TEXT);
        CREATE TABLE conversations (id INTEGER PRIMARY KEY, character_id INTEGER);
        CREATE TABLE character_exemplars (id INTEGER PRIMARY KEY, character_id INTEGER);
        CREATE TABLE persona_profiles (id INTEGER PRIMARY KEY, character_card_id INTEGER);
        INSERT INTO vn_asset_packs VALUES (1, 10, NULL), (2, 20, '{"lead": 20, "guest": 10}');
        """
    )

    class _Tx:
        def __enter__(self) -> sqlite3.Connection:
            return conn

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_db = SimpleNamespace(
        client_id="client-1",
        transaction=lambda: _Tx(),
        character_store=MagicMock(),
    )
    repo = VNAssetPacksRepository.__new__(VNAssetPacksRepository)
    repo.db = fake_db  # type: ignore[assignment]  # minimal test stub
    repo._schema_initialized = True
    repo.get_character = lambda cid: {"id": cid, "version": 1, "client_id": "client-1"}  # type: ignore[method-assign]  # stub

    assert repo.retire_import_character(character_id=10, pack_id=1) is False
    fake_db.character_store.update_character_card.assert_not_called()
    conn.close()


# ---------------------------------------------------------------------------
# PR #5043: family_wizard DuplicateUserError retry & RegistrationError 4xx, Guardian_DB legacy invite guard
# ---------------------------------------------------------------------------


def test_guardian_db_blocks_resend_and_reissue_for_already_accepted_member(tmp_path: Path) -> None:
    db = GuardianDB(db_path=str(tmp_path / "guardian.db"))
    draft_id = db.create_household_draft("owner-1", mode="family", name="Home")
    member_id = db.add_household_member_draft(draft_id, "dependent", "Kid", account_mode="invite_new")
    first_invite_id = db.create_household_member_invite(draft_id, member_id, "guardian_copy")
    # Simulate legacy DB state: member accepted via older invite, while a newer duplicate invite exists.
    with db.household_invite_transaction() as conn:
        conn.execute(
            "UPDATE guardian_household_member_drafts SET invite_status = 'accepted' WHERE id = ?",
            (member_id,),
        )
    assert (
        db.update_household_member_invite_status(
            first_invite_id, status="sent", increment_resend_count=True
        )
        is False
    )
    with pytest.raises(InviteConflict, match="accepted"):
        db.reissue_household_member_invite(first_invite_id)


@pytest.mark.asyncio
async def test_family_wizard_register_maps_registration_errors_and_recovers_duplicate_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import family_wizard as fw
    from tldw_Server_API.app.api.v1.schemas.family_wizard_schemas import HouseholdInviteAcceptRegisterRequest
    from tldw_Server_API.app.core.config import settings as app_settings
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    base = tmp_path / "user_databases"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    monkeypatch.setitem(app_settings, "USER_DB_BASE_DIR", str(base))
    db = GuardianDB(db_path=str(DatabasePaths.get_guardian_db_path(73)))
    draft_id = db.create_household_draft("73", mode="family", name="Home")
    member_id = db.add_household_member_draft(draft_id, "dependent", "Kid", account_mode="invite_new")
    invite_id = db.create_household_member_invite(draft_id, member_id, "guardian_copy")
    invite = db.get_household_member_invite(invite_id)
    assert invite is not None

    body = HouseholdInviteAcceptRegisterRequest(
        token=invite["invite_token"],
        username="kiduser",
        email="kid@example.com",
        password="ValidPassword123!",
    )

    # WeakPasswordError -> HTTP 400 (never 500) and releases reservation
    class _WeakSvc:
        async def register_user(self, **_kwargs: Any) -> dict[str, Any]:
            raise WeakPasswordError("too weak")

    with pytest.raises(HTTPException) as exc:
        await fw.accept_household_invite_register(body, registration_service=_WeakSvc())
    assert exc.value.status_code == 400
    assert exc.value.detail == "Password does not meet requirements."

    # RegistrationDisabledError -> HTTP 403 with generic safe message
    class _DisabledSvc:
        async def register_user(self, **_kwargs: Any) -> dict[str, Any]:
            raise RegistrationDisabledError()

    with pytest.raises(HTTPException) as exc:
        await fw.accept_household_invite_register(body, registration_service=_DisabledSvc())
    assert exc.value.status_code == 403
    assert exc.value.detail == "Registration is currently disabled."

    # Retry after transient failure followed by DuplicateUserError from another user -> releases reservation + 409
    class _TransientThenDupSvc:
        def __init__(self) -> None:
            self.attempt = 0

        async def registered_user_id(self, _uuid: str, **_kwargs: Any) -> str | None:
            return None

        async def register_user(self, **_kwargs: Any) -> dict[str, Any]:
            self.attempt += 1
            if self.attempt == 1:
                raise TimeoutError("transient")
            raise DuplicateUserError("username taken")

    svc = _TransientThenDupSvc()
    with pytest.raises(TimeoutError):
        await fw.accept_household_invite_register(body, registration_service=svc)
    with pytest.raises(HTTPException) as exc:
        await fw.accept_household_invite_register(body, registration_service=svc)
    assert exc.value.status_code == 409
    assert exc.value.detail == "Username or email already exists."
    # Reservation must now be released so switching username succeeds instead of staying permanently wedged.
    with db.household_invite_transaction() as conn:
        assert db._invite_registration(conn, member_id) is None

    # Retry where DuplicateUserError races with our own already-created user -> resumes acceptance
    class _RaceResumeSvc:
        def __init__(self) -> None:
            self.lookups = 0

        async def registered_user_id(self, _uuid: str, **_kwargs: Any) -> str | None:
            self.lookups += 1
            return None if self.lookups == 1 else "resumed-user-42"

        async def register_user(self, **_kwargs: Any) -> dict[str, Any]:
            if self.lookups == 0:
                raise TimeoutError("transient")
            raise DuplicateUserError("username taken")

    resume_svc = _RaceResumeSvc()
    with pytest.raises(TimeoutError):
        await fw.accept_household_invite_register(body, registration_service=resume_svc)
    resumed = await fw.accept_household_invite_register(body, registration_service=resume_svc)
    assert resumed.user_id == "resumed-user-42"


# ---------------------------------------------------------------------------
# PR #5188: notifications SSE bounded DB errors & Collections_DB snooze SQL plan
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_notifications_stream_stops_on_persistent_and_non_transient_db_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import notifications as notif_ep

    monkeypatch.setenv("NOTIFICATIONS_STREAM_POLL_SEC", "0.01")
    monkeypatch.setenv("NOTIFICATIONS_STREAM_HEARTBEAT_SEC", "10.0")

    fake_dep_db = SimpleNamespace(user_id="1")

    # 1. Persistent DatabaseError stops at max_consecutive_errors (3) and emits stream_interrupted.
    calls = 0

    class _FailingDB:
        def __enter__(self) -> _FailingDB:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def list_user_notifications_after_id(self, **_kwargs: Any) -> list[Any]:
            nonlocal calls
            calls += 1
            raise DatabaseError("persistent outage")

    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: _FailingDB()))
    resp = await notif_ep.stream_notifications(after=0, last_event_id=None, db=fake_dep_db, _principal=None)
    chunks: list[str] = []
    async for chunk in resp.body_iterator:
        chunks.append(chunk.decode() if isinstance(chunk, bytes) else str(chunk))
    joined = "".join(chunks)
    assert calls == 3
    assert "stream_interrupted" in joined

    # 2. Non-transient AuthorizationDeniedError stops immediately on first attempt.
    auth_calls = 0

    class _AuthDeniedDB(_FailingDB):
        def list_user_notifications_after_id(self, **_kwargs: Any) -> list[Any]:
            nonlocal auth_calls
            auth_calls += 1
            raise AuthorizationDeniedError("rls denied")

    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: _AuthDeniedDB()))
    resp2 = await notif_ep.stream_notifications(after=0, last_event_id=None, db=fake_dep_db, _principal=None)
    chunks2: list[str] = []
    async for chunk in resp2.body_iterator:
        chunks2.append(chunk.decode() if isinstance(chunk, bytes) else str(chunk))
    assert auth_calls == 1
    assert "stream_interrupted" in "".join(chunks2)

    # 3. Send timeout on a real SSEStream flushes a clean stream_interrupted error frame.
    import asyncio
    from tldw_Server_API.app.core.Streaming.streams import SSEStream

    async def _slow_send(self: SSEStream, *_a: Any, **_kw: Any) -> None:
        await asyncio.sleep(0.5)

    monkeypatch.setenv("NOTIFICATIONS_STREAM_SEND_TIMEOUT_SEC", "0.05")
    monkeypatch.setattr(SSEStream, "send_event", _slow_send)
    resp3 = await notif_ep.stream_notifications(after=0, last_event_id=None, db=fake_dep_db, _principal=None)
    chunks3: list[str] = []
    async for chunk in resp3.body_iterator:
        chunks3.append(chunk.decode() if isinstance(chunk, bytes) else str(chunk))
    joined3 = "".join(chunks3)
    assert "stream_interrupted" in joined3
    assert "id:[DONE]" not in joined3


def test_collections_db_snooze_queries_and_notification_link_index(tmp_path: Path) -> None:
    cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    backend = DatabaseBackendFactory.create_backend(cfg)
    cdb = CollectionsDatabase(user_id="1", backend=backend)
    try:
        with cdb.backend.transaction() as conn:
            indexes = {
                row["name"]
                for row in cdb.backend.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'", connection=conn
                ).rows
            }
            assert "idx_user_notifications_user_link" in indexes

            # Verify parameterized enabled = ? and explicit n.snooze_task_id = t.id work cleanly.
            total, legacy = cdb.count_notification_snoozes(title_prefix="Snoozed: ", connection=conn)
            assert total == 0 and legacy is False
            assert cdb.list_linked_notification_snoozes(limit=10, notification_ids=[1], connection=conn) == []
            assert cdb.list_unlinked_snooze_tasks(title_prefix="Snoozed: ", connection=conn) == []
            assert cdb.list_user_legacy_snooze_candidate_notifications(title_prefix="Snoozed: ", connection=conn) == []
    finally:
        cdb.close()


# ---------------------------------------------------------------------------
# PR #5179: Personalization suppressed read-only path, per-reflection dedupe_key, PG owner resolution
# ---------------------------------------------------------------------------


def test_companion_reflection_per_reflection_dedupe_and_pg_owner_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdb = PersonalizationDB(db_path=str(tmp_path / "pers.db"))
    cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "col.db"))
    cdb = CollectionsDatabase(user_id="1", backend=DatabaseBackendFactory.create_backend(cfg))
    try:
        pdb.update_profile("1", enabled=1)
        pdb.insert_companion_activity_event(
            user_id="1",
            event_type="reading_item_saved",
            source_type="reading_item",
            source_id="101",
            surface="reading",
            dedupe_key="reading_item_saved:101",
            tags=["project-alpha", "research"],
            provenance={"capture_mode": "explicit", "source_ids": ["101"]},
            metadata={"title": "Alpha kickoff"},
        )
        pdb.insert_companion_activity_event(
            user_id="1",
            event_type="watchlist_source_created",
            source_type="watchlist_source",
            source_id="202",
            surface="watchlists",
            dedupe_key="watchlist_source_created:202",
            tags=["project-alpha", "monitoring"],
            provenance={"capture_mode": "explicit", "source_ids": ["202"]},
            metadata={"title": "Alpha monitoring feed"},
        )
        now = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
        res1 = run_companion_reflection_job(
            user_id="1",
            cadence="daily",
            now=now,
            personalization_db=pdb,
            collections_db=cdb,
        )
        assert res1["status"] == "completed"
        first_notif_id = res1["notification_id"]
        first_ref_id = res1["reflection_id"]
        assert first_notif_id is not None

        # Simulate PersonalizationDB.purge_user without clearing Collections notifications, then re-enabling.
        pdb.purge_user("1")
        pdb.update_profile("1", enabled=1)
        pdb.insert_companion_activity_event(
            user_id="1",
            event_type="reading_item_saved",
            source_type="reading_item",
            source_id="303",
            surface="reading",
            dedupe_key="reading_item_saved:303",
            tags=["project-beta", "research"],
            provenance={"capture_mode": "explicit", "source_ids": ["303"]},
            metadata={"title": "Beta kickoff"},
        )
        pdb.insert_companion_activity_event(
            user_id="1",
            event_type="watchlist_source_created",
            source_type="watchlist_source",
            source_id="404",
            surface="watchlists",
            dedupe_key="watchlist_source_created:404",
            tags=["project-beta", "monitoring"],
            provenance={"capture_mode": "explicit", "source_ids": ["404"]},
            metadata={"title": "Beta monitoring feed"},
        )
        res2 = run_companion_reflection_job(
            user_id="1",
            cadence="daily",
            now=now,
            personalization_db=pdb,
            collections_db=cdb,
        )
        assert res2["status"] == "completed"
        assert res2["reflection_id"] != first_ref_id
        # Per-reflection dedupe_key ensures res2 creates a matching notification instead of returning stale first_notif_id.
        assert res2["notification_id"] != first_notif_id

        # purge_companion_scope cleans up the new reflection notification cleanly.
        purged = purge_companion_scope(user_id="1", scope="reflections", personalization_db=pdb, collections_db=cdb)
        assert purged["deleted_counts"]["notifications"] >= 1

        # Suppressed reflection retry skips immediate write transaction and never opens CollectionsDatabase.
        pdb.update_profile("1", enabled=0)
        tx_calls = 0
        orig_tx = pdb.transaction

        def _counting_tx(*args: Any, **kwargs: Any) -> Any:
            nonlocal tx_calls
            tx_calls += 1
            return orig_tx(*args, **kwargs)

        monkeypatch.setattr(pdb, "transaction", _counting_tx)
        monkeypatch.setattr(
            CollectionsDatabase,
            "for_user",
            classmethod(lambda cls, **_kw: (_ for _ in ()).throw(AssertionError("should not open collections DB"))),
        )
        suppressed = run_companion_reflection_job(
            user_id="1",
            cadence="daily",
            now=now,
            personalization_db=pdb,
        )
        assert suppressed["status"] == "skipped"
        assert tx_calls == 0

        # On PostgreSQL content backend config, resolve_collections_owner_user_id preserves canonical logical user_id.
        monkeypatch.setattr(
            "tldw_Server_API.app.core.DB_Management.content_backend.load_content_db_settings",
            lambda _cfg: SimpleNamespace(backend_type=BackendType.POSTGRESQL),
        )
        assert resolve_collections_owner_user_id("legacy-user-abc") == "legacy-user-abc"
    finally:
        cdb.close()


# ---------------------------------------------------------------------------
# PR #5145: Watchlists PG < 16 guard, get_job BIGINT bounds, create_job next_run_at
# ---------------------------------------------------------------------------


def test_watchlists_get_job_bounds_and_create_job_next_run_at_and_pg15_guard(tmp_path: Path) -> None:
    cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "wl.db"))
    wdb = WatchlistsDatabase(user_id=1, backend=DatabaseBackendFactory.create_backend(cfg))
    try:
        with pytest.raises(KeyError, match="job_not_found"):
            wdb.get_job(2**63)
        with pytest.raises(KeyError, match="job_not_found"):
            wdb.get_job(0)

        wl = wdb.ensure_default_watchlist()
        job = wdb.create_job(
            name="Feed Job",
            description="desc",
            scope_json="{}",
            schedule_expr="0 * * * *",
            schedule_timezone="UTC",
            active=True,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json="{}",
            output_prefs_json="{}",
            watchlist_id=wl.id,
            next_run_at="2026-06-01T00:00:00Z",
        )
        assert job.next_run_at == "2026-06-01T00:00:00Z"

        # Verify PG schema init creates permanent watchlists_is_feed(text) and PG < 16 read path runs zero DDL.
        executed_sql: list[str] = []

        class _FakePgConn:
            info = SimpleNamespace(server_version=150004)

        class _FakeResult:
            def __init__(self, rows: list[dict[str, Any]], first: dict[str, Any] | None = None) -> None:
                self.rows = rows
                self.first = first
                self.scalar = next(iter(first.values())) if first else None

            def __iter__(self) -> Any:
                return iter(self.rows)

        class _FakePgBackend:
            backend_type = BackendType.POSTGRESQL

            def create_tables(self, _ddl: str) -> None:
                return None

            def get_table_info(self, _table: str, connection: Any = None) -> list[dict[str, str]]:
                return [{"name": "wf_schedule_id"}, {"name": "collections_feed_binding_json"}]

            def transaction(self) -> Any:
                class _Ctx:
                    def __enter__(self) -> _FakePgConn:
                        return _FakePgConn()

                    def __exit__(self, *_a: Any) -> None:
                        return None

                return _Ctx()

            def execute(self, sql: str, params: Any = None, connection: Any = None) -> Any:
                executed_sql.append(sql)
                if "COUNT(*)" in sql:
                    return _FakeResult([{"cnt": 0}], first={"cnt": 0})
                return _FakeResult([])

        pg_wdb = WatchlistsDatabase(user_id=1, backend=_FakePgBackend())  # type: ignore[arg-type]  # minimal PG fake backend
        assert any("CREATE OR REPLACE FUNCTION watchlists_is_feed" in s for s in executed_sql)
        executed_sql.clear()

        rows, total = pg_wdb.list_collection_feeds(q=None, limit=10, offset=0)
        assert rows == [] and total == 0
        assert not any("CREATE OR REPLACE FUNCTION" in s for s in executed_sql)
        assert any("watchlists_is_feed(settings_json)" in s for s in executed_sql)
    finally:
        wdb.backend.get_pool().close_all()
