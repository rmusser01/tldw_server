"""Check skill bundle publication through competing services and interrupted writes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Skills.exceptions import (
    SkillConflictError,
    SkillNotFoundError,
    SkillsError,
    SkillValidationError,
)
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
NAME = "publication"


class Interruption(BaseException):
    """Leave disk state in place as if the process exited without an exception handler."""


@pytest.fixture
def editors(tmp_path: Path) -> Iterator[tuple[SkillsService, SkillsService]]:
    """Independent connections to a single owner's store and file root."""
    one, two = [CharactersRAGDB(tmp_path / "db.sqlite", client_id=client) for client in ("one", "two")]
    try:
        yield SkillsService(1, tmp_path, db=one), SkillsService(1, tmp_path, db=two)
    finally:
        for db in (one, two):
            db.close_all_connections()


async def seed(service: SkillsService) -> int:
    """Create a two-file bundle and return its original version."""
    skill = await service.create_skill(NAME, "Original", supporting_files={"notes.md": "old"})
    return skill["version"]


@pytest.mark.parametrize("support_only", [True, False])
async def test_interrupt_before_update_commit_restores_whole_version(editors, monkeypatch, support_only):
    first, restarted = editors
    version = await seed(first)

    def interrupt(*args, **kwargs):
        raise Interruption

    monkeypatch.setattr(first.db, "update_skill_registry", interrupt)
    with pytest.raises(Interruption):
        await first.update_skill(
            NAME,
            content=None if support_only else "Changed",
            supporting_files={"notes.md": None, "new.md": "replacement"},
            expected_version=version,
        )

    await restarted.list_skills()
    directory = restarted.skills_dir / NAME
    assert (directory / "SKILL.md").read_text() == "Original"
    assert (directory / "notes.md").read_text() == "old"
    assert not (directory / "new.md").exists()
    assert restarted.db.get_skill_registry(NAME)["version"] == version
    assert not list(restarted.skills_dir.glob(".replacing-*"))


@pytest.mark.parametrize("operation", ["update", "overwrite", "delete"])
async def test_commit_acknowledgement_failure_keeps_committed_bundle(editors, monkeypatch, operation):
    service, restarted = editors
    version = await seed(service)
    method = "mark_skill_registry_deleted" if operation == "delete" else "update_skill_registry"
    commit = getattr(service.db, method)

    def commit_then_fail(*args, **kwargs):
        commit(*args, **kwargs)
        raise CharactersRAGDBError("lost acknowledgement")

    monkeypatch.setattr(service.db, method, commit_then_fail)
    with pytest.raises(SkillsError):
        if operation == "delete":
            await service.delete_skill(NAME, expected_version=version)
        elif operation == "overwrite":
            await service.import_skill(name=NAME, content="Changed", overwrite=True, expected_version=version)
        else:
            await service.update_skill(NAME, supporting_files={"notes.md": "new"}, expected_version=version)
    await restarted.list_skills()
    row = restarted.db.get_skill_registry(NAME, include_deleted=True)
    assert row["version"] == version + 1
    directory = Path(row["directory_path"])
    if operation == "delete":
        assert row["deleted"] and not (restarted.skills_dir / NAME).exists()
        assert (directory / "notes.md").read_text() == "old"
    elif operation == "overwrite":
        assert (directory / "SKILL.md").read_text().endswith("Changed")
        assert not (directory / "notes.md").exists()
    else:
        assert (directory / "notes.md").read_text() == "new"


async def test_invalid_patch_does_not_write_main_file_first(editors):
    service, restarted = editors
    version = await seed(service)
    with pytest.raises(SkillValidationError):
        await service.update_skill(NAME, content="Invalid patch", supporting_files={"SKILL.md": "duplicate"})
    await restarted.list_skills()
    assert (service.skills_dir / NAME / "SKILL.md").read_text() == "Original"
    assert restarted.db.get_skill_registry(NAME)["version"] == version


async def test_patch_preserves_unedited_assets_and_empty_directories(editors):
    service, _ = editors
    version = await seed(service)
    directory = service.skills_dir / NAME
    (directory / "unused").mkdir()
    (directory / "asset.bin").write_bytes(bytes(range(256)))
    with pytest.raises(SkillValidationError, match="UTF-8"):
        await service.update_skill(NAME, content="Changed", expected_version=version)
    assert (directory / "SKILL.md").read_text() == "Original"
    assert (directory / "asset.bin").read_bytes() == bytes(range(256))
    assert service.db.get_skill_registry(NAME)["version"] == version

    # Preserve exact bytes for assets in the current UTF-8 bundle format.
    asset = "café\r\nnext line\r\n".encode()
    (directory / "asset.bin").write_bytes(asset)
    result = await service.update_skill(NAME, content="Changed", expected_version=version)
    assert result["version"] == version + 1
    assert (directory / "unused").is_dir()
    assert (directory / "asset.bin").read_bytes() == asset
    assert (directory / "notes.md").read_text() == "old"


@pytest.mark.parametrize("delete", [False, True])
async def test_same_version_only_winner_changes_files(editors, delete):
    first, second = editors
    version = await seed(first)
    one = first.update_skill(NAME, supporting_files={"notes.md": "first"}, expected_version=version)
    two = (
        second.delete_skill(NAME, expected_version=version)
        if delete
        else second.update_skill(
            NAME, content="second", supporting_files={"notes.md": "second"}, expected_version=version
        )
    )
    results = await asyncio.gather(one, two, return_exceptions=True)
    winners = [i for i, result in enumerate(results) if not isinstance(result, BaseException)]
    assert len(winners) == 1, results
    winner = winners[0]
    assert isinstance(results[1 - winner], (SkillConflictError, SkillNotFoundError))
    row = first.db.get_skill_registry(NAME, include_deleted=True)
    assert row["version"] == version + 1
    directory = Path(row["directory_path"])
    assert bool(row["deleted"]) == bool(winner and delete)
    assert (directory / "SKILL.md").read_text() == ("second" if winner and not delete else "Original")
    assert (directory / "notes.md").read_text() == ("old" if winner and delete else ("second" if winner else "first"))


@pytest.mark.parametrize("operation", ["update", "overwrite"])
async def test_failed_supporting_write_never_publishes_partial_bundle(editors, monkeypatch, operation):
    """A failed second file leaves the previous publication intact across restart."""
    from tldw_Server_API.app.core.Skills.exceptions import SkillStorageError

    service, restarted = editors
    version = await seed(service)
    main = service.skills_dir / NAME / "SKILL.md"
    write = Path.write_text
    observed = []

    def fail_notes(path, content, *args, **kwargs):
        if path.name == "notes.md":
            observed.append(main.read_text())
            raise OSError("disk full")
        return write(path, content, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_notes)
    with pytest.raises(SkillStorageError):
        opts = {
            "name": NAME,
            "content": "Changed",
            "supporting_files": {"notes.md": "new"},
            "expected_version": version,
        }
        if operation == "overwrite":
            await service.import_skill(**opts, overwrite=True)
        else:
            await service.update_skill(**opts)
    assert observed == ["Original"]
    await restarted.list_skills()
    assert restarted.db.get_skill_registry(NAME)["version"] == version
    assert main.read_text() == "Original"
    assert (main.parent / "notes.md").read_text() == "old"
    assert not list(service.skills_dir.glob(".staging-*"))


async def test_repair_ack_failure_does_not_block_the_next_edit(editors, monkeypatch):
    """A committed encoding repair remains editable after losing its acknowledgement."""
    service, restarted = editors
    version = await seed(service)
    directory = service.skills_dir / NAME
    asset = directory / "notes.md"
    asset.write_bytes(b"\xff")
    commit = service.db.update_skill_registry

    def commit_then_fail(*args, **kwargs):
        commit(*args, **kwargs)
        raise CharactersRAGDBError("lost acknowledgement")

    monkeypatch.setattr(service.db, "update_skill_registry", commit_then_fail)
    with pytest.raises(SkillsError):
        await service.update_skill(NAME, supporting_files={"notes.md": "fixed"}, expected_version=version)
    assert asset.read_bytes() == b"fixed"
    assert restarted.db.get_skill_registry(NAME)["version"] == version + 1
    result = await restarted.update_skill(NAME, content="Next edit", expected_version=version + 1)
    assert result["version"] == version + 2
    assert asset.read_bytes() == b"fixed"


async def test_interrupt_after_repair_commit_recovers_on_restart(editors, monkeypatch):
    """A crash right after committing a damaged-bundle repair still clears its backup on restart."""
    service, restarted = editors
    version = await seed(service)
    directory = service.skills_dir / NAME
    asset = directory / "notes.md"
    asset.write_bytes(b"\xff")
    commit = service.db.update_skill_registry

    def commit_then_interrupt(*args, **kwargs):
        commit(*args, **kwargs)
        raise Interruption

    monkeypatch.setattr(service.db, "update_skill_registry", commit_then_interrupt)
    with pytest.raises(Interruption):
        await service.update_skill(NAME, supporting_files={"notes.md": "fixed"}, expected_version=version)

    assert list(service.skills_dir.glob(".replacing-*"))
    await restarted.list_skills()
    assert not list(restarted.skills_dir.glob(".replacing-*"))
    result = await restarted.update_skill(NAME, content="After restart", expected_version=version + 1)
    assert result["version"] == version + 2
    assert asset.read_bytes() == b"fixed"


async def test_delete_pre_commit_failure_restores_damaged_bundle(editors, monkeypatch):
    """A pre-commit DB error during delete restores the original bundle even if a file is non-UTF-8."""
    service, _ = editors
    version = await seed(service)
    directory = service.skills_dir / NAME
    asset = directory / "notes.md"
    asset.write_bytes(b"\xff")

    def fail_before_commit(*args, **kwargs):
        raise CharactersRAGDBError("pre-commit failure")

    monkeypatch.setattr(service.db, "mark_skill_registry_deleted", fail_before_commit)
    with pytest.raises(SkillsError):
        await service.delete_skill(NAME, expected_version=version)

    assert directory.is_dir()
    assert asset.read_bytes() == b"\xff"
    assert not list(service.trash_dir.glob("*"))
