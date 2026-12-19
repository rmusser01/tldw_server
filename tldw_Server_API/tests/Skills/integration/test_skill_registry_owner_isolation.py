"""Shared Skill registry ownership must survive another user's filesystem sync."""

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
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
async def test_supporting_patch_publishes_one_version_only_for_its_owner(skill_owners):
    """Exercise file publication and stale-version rejection with restricted PostgreSQL roles."""
    from tldw_Server_API.app.core.Skills.exceptions import SkillConflictError

    alice, bob = skill_owners
    name = "shared-owner-check"
    for service in (alice, bob):
        with chacha_operation(independent=True):
            await service.create_skill(name, RAW, supporting_files={"guide.md": "original"})
    before = registry(bob, name)
    with chacha_operation(independent=True):
        saved = await alice.update_skill(name, supporting_files={"guide.md": "v2"}, expected_version=1)
    with chacha_operation(independent=True), pytest.raises(SkillConflictError):
        await alice.update_skill(name, supporting_files={"guide.md": "stale"}, expected_version=1)
    assert saved["version"] == registry(alice, name)["version"] == 2
    assert (alice.skills_dir / name / "guide.md").read_text() == "v2"
    assert registry(bob, name) == before
    assert (bob.skills_dir / name / "guide.md").read_text() == "original"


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
