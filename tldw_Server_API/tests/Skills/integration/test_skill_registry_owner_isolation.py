"""Shared Skill registry ownership must survive another user's filesystem sync."""

import inspect
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Context_Integrity.models import ContextIntegrityBootState
from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityResolver
from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Skills.execution_snapshot import _SnapshotError, load_skill_run_snapshot
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

pytestmark = pytest.mark.integration
RAW = "---\nname: shared-owner-check\ndescription: Owned registry test\n---\nReturn the supplied text."


@pytest.fixture
def skill_owners(pg_restricted_backend, tmp_path):
    handles = []
    try:
        services = []
        for owner in (1, 2):
            root = tmp_path / str(owner)
            with chacha_operation(independent=True):
                db = CharactersRAGDB(root / "ChaChaNotes.db", client_id=str(owner), backend=pg_restricted_backend)
                handles.append(db)
                service = SkillsService(owner, root, db=db, sync_interval=0)
            db._discard_legacy_checkout()
            services.append(service)
        yield services
    finally:
        for db in reversed(handles):
            db._discard_legacy_checkout()
            db.close_all_connections()


@chacha_operation(independent=True)
def registry(service, name):
    with service.db.transaction():
        return service.db.get_skill_registry(name, include_deleted=True)


@pytest.fixture
def load_snapshot(skill_owners, pg_restricted_backend, monkeypatch):
    alice, _ = skill_owners
    monkeypatch.setenv("USER_DB_BASE_DIR", str(alice.base_path.parent.resolve()))
    monkeypatch.setattr(chacha, "get_content_backend", lambda config: pg_restricted_backend)
    resolver = ContextIntegrityResolver(ContextIntegrityBootState("enforce", False, None, None))

    def load(service, content, timeout=5):
        directory = service.skills_dir / "review"
        directory.mkdir(exist_ok=True)
        raw = f"---\ncontext: fork\n---\n{content}".encode()
        (directory / "SKILL.md").write_bytes(raw)
        resolver.approve_asset_digest(
            service._skill_asset_id("review"), digest=service._skill_digest("review", {"SKILL.md": raw})
        )
        return load_skill_run_snapshot(
            user_id=service.user_id,
            db_path=service.base_path.resolve() / "ChaChaNotes.db",
            name="review",
            resolver=resolver,
            deadline=time.monotonic() + timeout,
        )

    return load


def test_execution_snapshots_keep_same_name_revisions_owner_scoped(skill_owners, load_snapshot):
    alice, bob = skill_owners
    load = load_snapshot
    assert load(alice, "first").version == 1
    assert load(bob, "second").content == "second"
    before = registry(bob, "review")
    assert load(alice, "updated").version == 2
    assert registry(bob, "review") == before
    assert registry(alice, "review")["uuid"] != before["uuid"]


def test_successful_snapshot_resets_deadline_for_next_borrower(skill_owners, load_snapshot, pg_restricted_backend):
    pool = pg_restricted_backend.get_pool()
    load_snapshot(skill_owners[0], "first", timeout=1)
    with pool.connection() as conn:
        assert conn.operation_deadline is None
        assert conn.execute("SELECT 1 AS ok").fetchone()["ok"] == 1
        if "timeout" in inspect.signature(conn.notifies).parameters:
            assert not list(conn.notifies(timeout=0))


def test_registry_verified_once_per_snapshot(skill_owners, load_snapshot, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import skill_registry_schema

    verify = Mock(wraps=skill_registry_schema.verify_postgres_skill_registry)
    monkeypatch.setattr(skill_registry_schema, "verify_postgres_skill_registry", verify)
    for count, content in enumerate(("first", "first", "updated"), start=1):
        load_snapshot(skill_owners[0], content)
        assert verify.call_count == count


@pytest.mark.parametrize("phase", ["scope", "owner", "late", "reset"])
def test_snapshot_budget_covers_postgres_io(phase, skill_owners, load_snapshot, pg_restricted_backend, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends import postgresql_backend as pg

    alice, _ = skill_owners
    load_snapshot(alice, "first")
    pool = pg_restricted_backend.get_pool()
    apply_scope = pool._apply_scope_settings
    original_reset = pg._reset_pooled_connection
    original_update = CharactersRAGDB.update_skill_registry
    delayed = []

    def delay(conn):
        delayed.append(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT pg_sleep(3)")

    def scope(conn):
        if phase == "scope":
            delay(conn)
        apply_scope(conn)

    def reset(conn):
        if phase == "reset":
            delay(conn)
        original_reset(conn)

    def late_update(db, *args, **kwargs):
        time.sleep(0.7)
        delay(db.get_connection()._connection)
        return original_update(db, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pool, "_apply_scope_settings", scope)
        patch.setattr(pg, "_reset_pooled_connection", reset)
        if phase == "owner":
            get = pool.get_connection

            def checkout(**kwargs):
                conn = get(**kwargs)
                cursor = conn.cursor

                def slow_owner(*args, **kw):
                    patch.setattr(conn, "cursor", cursor)
                    delay(conn)
                    return cursor(*args, **kw)

                patch.setattr(conn, "cursor", slow_owner)
                return conn

            patch.setattr(pool, "get_connection", checkout)
        if phase == "late":
            patch.setattr(CharactersRAGDB, "update_skill_registry", late_update)
        start = time.monotonic()
        with pytest.raises(_SnapshotError, match="unavailable"):
            load_snapshot(alice, "updated", timeout=1)
        assert time.monotonic() - start < 1.5
        assert len(delayed) == 1 and delayed[0].closed

    assert load_snapshot(alice, "updated").version == 2


def test_snapshot_releases_checkout_while_registry_row_is_locked(
    skill_owners, load_snapshot, pg_restricted_backend, monkeypatch
):
    alice, _ = skill_owners
    assert load_snapshot(alice, "first").version == 1
    before = registry(alice, "review")
    pool = pg_restricted_backend.get_pool()
    returned = Mock(wraps=pool.return_connection)
    monkeypatch.setattr(pool, "return_connection", returned)
    execute = Mock(wraps=pg_restricted_backend.execute)
    monkeypatch.setattr(pg_restricted_backend, "execute", execute)

    class RollbackWriter(Exception):
        """Release the competing writer without changing the original revision."""

    with ThreadPoolExecutor(max_workers=1) as worker, pytest.raises(RollbackWriter):
        with chacha_operation(independent=True), alice.db.transaction():
            alice.db.update_skill_registry("review", {"description": "busy"}, expected_version=1)
            returned.reset_mock()
            execute.reset_mock()
            pending = worker.submit(load_snapshot, alice, "updated", 0.5)
            with pytest.raises(_SnapshotError, match="unavailable"):
                pending.result(timeout=3)
            assert any(call.args[0].lstrip().startswith("UPDATE skill_registry") for call in execute.call_args_list)
            returned.assert_called_once()
            raise RollbackWriter

    assert registry(alice, "review") == before
    assert load_snapshot(alice, "updated").version == 2


@pytest.mark.asyncio
async def test_foreign_empty_sync_cannot_change_saved_skill_version(skill_owners):
    alice, bob = skill_owners
    with chacha_operation(independent=True):
        created = await alice.create_skill("shared-owner-check", RAW)
    before = registry(alice, "shared-owner-check")
    with chacha_operation(independent=True):
        await bob.list_skills()
    after = registry(alice, "shared-owner-check")
    assert before["uuid"] == created["id"]  # nosec B101 # Confirm the actual created registry row.
    assert after == before  # nosec B101 # Bob's empty filesystem cannot delete or version Alice's row.


@pytest.mark.asyncio
async def test_two_owners_can_save_the_same_skill_name(skill_owners):
    alice, bob = skill_owners
    with chacha_operation(independent=True):
        first = await alice.create_skill("shared-owner-check", RAW)
    with chacha_operation(independent=True):
        second = await bob.create_skill("shared-owner-check", RAW)
    assert first["id"] != second["id"]  # nosec B101 # Same public name has independent stable identities.
    assert [registry(s, "shared-owner-check")["version"] for s in (alice, bob)] == [1, 1]  # nosec B101 # Neither save mutates the peer.


@pytest.mark.asyncio
async def test_foreign_registry_read_cannot_see_owned_skill(skill_owners):
    alice, bob = skill_owners
    with chacha_operation(independent=True):
        await alice.create_skill("shared-owner-check", RAW)
    assert registry(bob, "shared-owner-check") is None  # nosec B101 # A known name does not grant tenant access.


@chacha_operation(independent=True)
def scoped_registry_call(service, method, *args, **kwargs):
    with service.db.transaction():
        return getattr(service.db, method)(*args, **kwargs)


@pytest.mark.asyncio
async def test_foreign_uuid_counts_and_mutations_remain_hidden(skill_owners):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError, InputError

    alice, bob = skill_owners
    with chacha_operation(independent=True):
        created = await alice.create_skill("shared-owner-check", RAW)
    before = registry(alice, "shared-owner-check")
    assert scoped_registry_call(bob, "get_skill_registry_by_uuid", created["id"]) is None  # nosec B101 # Known immutable ID grants no read authority.
    assert scoped_registry_call(bob, "count_skill_registry", include_deleted=True) == 0  # nosec B101 # Counts cannot expose the peer registry.
    for method, args, kwargs in (
        ("update_skill_registry", ("shared-owner-check", {"description": "foreign"}), {"expected_version": 1}),
        ("mark_skill_registry_deleted", ("shared-owner-check",), {"expected_version": 1}),
        ("restore_skill_registry", ("shared-owner-check", {}), {"expected_version": 1}),
        ("purge_skill_registry", ("shared-owner-check",), {"expected_version": 1}),
        ("bulk_mark_skill_registry_deleted", ([("shared-owner-check", 1)],), {}),
    ):
        with pytest.raises((ConflictError, InputError)):
            scoped_registry_call(bob, method, *args, **kwargs)
    assert registry(alice, "shared-owner-check") == before  # nosec B101 # Every denied mutation leaves all owner fields intact.


@pytest.mark.asyncio
async def test_same_name_mutations_trash_restore_and_purge_are_independent(skill_owners):
    alice, bob = skill_owners
    with chacha_operation(independent=True):
        await alice.create_skill("shared-owner-check", RAW)
    with chacha_operation(independent=True):
        await bob.create_skill("shared-owner-check", RAW)
    b_before = registry(bob, "shared-owner-check")
    scoped_registry_call(
        alice, "update_skill_registry", "shared-owner-check", {"description": "Alice only"}, expected_version=1
    )
    scoped_registry_call(alice, "mark_skill_registry_deleted", "shared-owner-check", expected_version=2)
    a_deleted = registry(alice, "shared-owner-check")
    assert registry(bob, "shared-owner-check") == b_before  # nosec B101 # Owner mutation/Trash does not touch equal peer names.
    scoped_registry_call(
        bob, "update_skill_registry", "shared-owner-check", {"description": "Bob only"}, expected_version=1
    )
    assert registry(alice, "shared-owner-check") == a_deleted  # nosec B101 # Peer update cannot restore or edit the deleted row.
    scoped_registry_call(alice, "restore_skill_registry", "shared-owner-check", {}, expected_version=3)
    a_restored = registry(alice, "shared-owner-check")
    scoped_registry_call(bob, "mark_skill_registry_deleted", "shared-owner-check", expected_version=2)
    scoped_registry_call(bob, "purge_skill_registry", "shared-owner-check", expected_version=3)
    assert registry(alice, "shared-owner-check") == a_restored  # nosec B101 # Peer purge leaves the complete restored owner row.
    assert registry(bob, "shared-owner-check") is None  # nosec B101 # Only Bob's equal-name row was removed.


@pytest.mark.asyncio
async def test_later_page_reappearance_changes_only_the_owner(skill_owners, monkeypatch):
    """A shared database must retain independent versions across page boundaries."""
    from tldw_Server_API.app.core.Skills import skills_service

    monkeypatch.setattr(skills_service, "SKILL_SYNC_PAGE_SIZE", 2)
    alice, bob = skill_owners
    for service in skill_owners:
        for name in ("alpha", "bravo", "charlie", "delta"):
            directory = service.skills_dir / name
            directory.mkdir()
            (directory / "SKILL.md").write_text(RAW.replace("shared-owner-check", name), encoding="utf-8")
        with chacha_operation(independent=True):
            await service.list_skills()
    peer = registry(bob, "delta")
    before = registry(alice, "delta")
    saved = alice.base_path / "saved"
    (alice.skills_dir / "delta").rename(saved)
    (alice.skills_dir / "charlie" / "SKILL.md").write_text(
        RAW.replace("shared-owner-check", "charlie").replace("Owned registry test", "Edited"),
        encoding="utf-8",
    )
    with chacha_operation(independent=True):
        await alice.list_skills()
    assert registry(alice, "delta")["deleted"]
    assert registry(alice, "charlie")["description"] == "Edited"
    saved.rename(alice.skills_dir / "delta")
    with chacha_operation(independent=True):
        fresh = SkillsService(alice.user_id, alice.base_path, db=alice.db)
        await fresh.list_skills()
    after = registry(alice, "delta")
    assert (after["uuid"], after["version"], after["deleted"]) == (before["uuid"], 3, False)
    assert registry(alice, "charlie")["version"] == 2
    assert registry(bob, "delta") == peer
    assert registry(bob, "charlie")["version"] == 1
