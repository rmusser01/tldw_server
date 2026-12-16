"""Contract tests for strict parsing and single-file execution capture."""

from __future__ import annotations

import errno
import hashlib
import os
import time
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Context_Integrity.models import ContextIntegrityBootState
from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityResolver
from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha
from tldw_Server_API.app.core.DB_Management.chacha import skill_execution
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
from tldw_Server_API.app.core.Skills import execution_snapshot as snapshot
from tldw_Server_API.app.core.Skills.skill_parser import SkillParser
from tldw_Server_API.app.core.Skills.skills_service import SkillsService


def _document(header: str, body: str = "Summarize the record.") -> bytes:
    return f"---\n{header}\n---\n{body}\n".encode()


_VALID = _document("context: fork")


@pytest.fixture
def registry(owner_dir, monkeypatch):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(owner_dir.parent))
    db = CharactersRAGDB(owner_dir / "ChaChaNotes.db", client_id="42")
    try:
        yield SkillsService(42, owner_dir, db=db)
    finally:
        db.close_all_connections()


def _approved(service, raw=_VALID, mode="enforce", degraded=False):
    resolver = ContextIntegrityResolver(ContextIntegrityBootState(mode, degraded, None, None))
    resolver.approve_asset_digest(
        service._skill_asset_id("review"), digest=service._skill_digest("review", {"SKILL.md": raw})
    )
    return resolver


def _load(service, resolver, seconds=5):
    return snapshot.load_skill_run_snapshot(
        user_id=service.user_id,
        db_path=service.base_path / "ChaChaNotes.db",
        name="review",
        resolver=resolver,
        deadline=snapshot.time.monotonic() + seconds,
    )


@pytest.mark.parametrize("description", ["", "description: Custom summary"])
def test_runner_first_indexing_preserves_discovery_description(registry, description):
    raw = _document(f"context: fork\n{description}", "# Heading\n\nFirst line\nand second.\n\nNext paragraph.")
    (registry.skills_dir / "review" / "SKILL.md").write_bytes(raw)
    expected = SkillParser().parse_content(raw.decode(), default_name="review").frontmatter.description
    _load(registry, _approved(registry, raw))
    assert registry.db.get_skill_registry("review")["description"] == expected


def test_targeted_insert_reuse_and_refresh(registry, monkeypatch):
    resolver = _approved(registry, mode="hardened")
    purposes = []
    check = resolver.require_digest_allowed

    def record(*args, **kwargs):
        purposes.append(kwargs["purpose"])
        return check(*args, **kwargs)

    monkeypatch.setattr(resolver, "require_digest_allowed", record)
    monkeypatch.setattr(CharactersRAGDB, "list_skill_registry", lambda *_a, **_kw: pytest.fail("catalog scan"))
    db = registry.db
    db.insert_skill_registry({"name": "other", "directory_path": "unused"})
    before = db.get_skill_registry("other")
    result = _load(registry, resolver)
    assert result.version == 1
    assert result.content == "Summarize the record."
    assert purposes == ["skill_execution"]
    assert _load(registry, resolver) == result
    row = db.get_skill_registry("review")
    assert row["file_hash"] == hashlib.sha256(_VALID).hexdigest()
    db.update_skill_registry("review", {"directory_path": "unused"}, 1)
    raw = _document("context: fork", "New instructions")
    (registry.skills_dir / "review" / "SKILL.md").write_bytes(raw)
    updated = _load(registry, _approved(registry, raw))
    assert (updated.version, updated.content) == (3, "New instructions")
    assert db.get_skill_registry("review")["uuid"] == row["uuid"]
    assert db.get_skill_registry("other") == before


@pytest.mark.parametrize("mode,degraded", [(None, False), ("audit_only", False), ("enforce", True)])
def test_non_enforcing_resolver_never_indexes(registry, mode, degraded):
    resolver = _approved(registry, mode=mode, degraded=degraded) if mode else None
    with pytest.raises(snapshot._SnapshotError, match="integrity_unavailable"):
        _load(registry, resolver)
    assert registry.db.get_skill_registry("review") is None


@pytest.mark.parametrize(
    "header,reason",
    [
        ("context: fork\nuser-invocable: false", "not_found"),
        ("context: fork\ndisable-model-invocation: true", "not_found"),
        ("context: fork\nmodel: 1", "not_found"),
        ("context: inline\nallowed-tools: [Read]", "requires_fork"),
        ("context: fork\nallowed-tools: [Read]\nmodel: custom", "tools_unsupported"),
        ("context: fork\nmodel: custom", "model_selector_unsupported"),
    ],
)
def test_visibility_precedes_eligibility_and_rejection_never_writes(registry, header, reason):
    raw = _document(header)
    (registry.skills_dir / "review" / "SKILL.md").write_bytes(raw)
    with pytest.raises(snapshot._SnapshotError, match="not_found"):
        _load(registry, _approved(registry))
    with pytest.raises(snapshot._SnapshotError, match=reason):
        _load(registry, _approved(registry, raw))
    assert registry.db.get_skill_registry("review") is None


def test_deleted_skill_stays_deleted_even_if_current_bytes_are_approved(registry):
    db = registry.db
    db.insert_skill_registry({"name": "review", "directory_path": "unused", "deleted": True})
    before = db.get_skill_registry("review", include_deleted=True)
    raw = _document("context: inline")
    (registry.skills_dir / "review" / "SKILL.md").write_bytes(raw)
    with pytest.raises(snapshot._SnapshotError, match="not_found"):
        _load(registry, _approved(registry, raw))
    assert db.get_skill_registry("review", include_deleted=True) == before


@pytest.mark.parametrize("change", ["file", "lock", "row"])
def test_change_after_write_aborts_snapshot_transaction(registry, monkeypatch, change):
    insert = CharactersRAGDB.insert_skill_registry

    def changed(db, payload):
        uuid = insert(db, payload)
        if change == "file":
            (registry.skills_dir / "review" / "SKILL.md").write_bytes(b"changed")
        elif change == "lock":
            registry.trash_lock_path.unlink()
            registry.trash_lock_path.touch()
        else:
            db.update_skill_registry("review", {"description": "changed"}, 1)
        return uuid

    monkeypatch.setattr(CharactersRAGDB, "insert_skill_registry", changed)
    with pytest.raises(snapshot._SnapshotError, match="changed"):
        _load(registry, _approved(registry))
    assert registry.db.get_skill_registry("review") is None


def test_existing_mutation_lock_blocks_capture_until_deadline(registry):
    lock = FileLock(registry.trash_lock_path)
    assert lock.acquire()
    try:
        with pytest.raises(snapshot._SnapshotError, match="unavailable"):
            _load(registry, _approved(registry), seconds=0.03)
    finally:
        lock.release()
    assert registry.db.get_skill_registry("review") is None


@pytest.mark.parametrize("late_checkout", [False, True])
def test_postgres_checkout_uses_remaining_snapshot_budget(registry, monkeypatch, late_checkout):
    now = 10.0
    monkeypatch.setattr(snapshot, "time", SimpleNamespace(monotonic=lambda: now))
    backend = MagicMock(backend_type=chacha.BackendType.POSTGRESQL)
    pool = backend.get_pool.return_value
    conn = pool.get_connection.return_value

    def get_pool():
        nonlocal now
        now += 0.75
        return pool

    def checkout(**kwargs):
        nonlocal now
        if not late_checkout:
            raise TimeoutError("private checkout detail")
        now += 0.5
        return conn

    backend.get_pool.side_effect = get_pool
    pool.get_connection.side_effect = checkout
    monkeypatch.setattr(chacha, "get_content_backend", lambda config: backend)
    with pytest.raises(snapshot._SnapshotError, match="^unavailable$"):
        _load(registry, _approved(registry), seconds=1)
    pool.get_connection.assert_called_once_with(timeout=0.25)
    conn.cursor.assert_not_called()
    if late_checkout:
        pool.return_connection.assert_called_once_with(conn)
    else:
        pool.return_connection.assert_not_called()


def test_sqlite_writer_contention_uses_budget_left_after_verification(registry, monkeypatch):
    now = 10.0
    monkeypatch.setattr(snapshot, "time", SimpleNamespace(monotonic=lambda: now))
    verify = skill_execution._verify_sqlite
    transaction = CharactersRAGDB.transaction
    observed = []

    def verify_schema(db, remaining):
        nonlocal now
        verify(db, remaining)
        observed.append(db.get_connection().execute("PRAGMA busy_timeout").fetchone()[0])
        now += 0.1095

    def begin(db):
        wait_ms = db.get_connection().execute("PRAGMA busy_timeout").fetchone()[0]
        observed.append(wait_ms)
        if wait_ms > 15:
            pytest.fail(f"Refusing to wait {wait_ms} ms on a held writer lock")
        return transaction(db)

    writer = registry.db.get_connection()
    original = writer.execute("PRAGMA busy_timeout").fetchone()[0]
    monkeypatch.setattr(skill_execution, "_verify_sqlite", verify_schema)
    monkeypatch.setattr(CharactersRAGDB, "transaction", begin)
    writer.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(snapshot._SnapshotError, match="^unavailable$"):
            _load(registry, _approved(registry), seconds=0.125)
    finally:
        writer.rollback()
    assert observed == [125, 15]
    assert writer.execute("PRAGMA busy_timeout").fetchone()[0] == original
    assert registry.db.get_skill_registry("review") is None


def test_sqlite_commit_cannot_reuse_transaction_start_budget(registry, monkeypatch):
    now = 10.0
    monkeypatch.setattr(snapshot, "time", SimpleNamespace(monotonic=lambda: now))
    transaction = CharactersRAGDB.transaction
    observed = []

    @contextmanager
    def delayed(db):
        nonlocal now
        with transaction(db) as conn:
            now += 0.75
            yield conn
            observed.append(conn.execute("PRAGMA busy_timeout").fetchone()[0])

    monkeypatch.setattr(CharactersRAGDB, "transaction", delayed)
    _load(registry, _approved(registry), seconds=1)
    assert observed == [250]


def test_lock_must_be_regular_and_not_linked(registry):
    registry.trash_lock_path.symlink_to(registry.skills_dir / "review" / "SKILL.md")
    with pytest.raises(snapshot._SnapshotError, match="unavailable"):
        _load(registry, _approved(registry))
    assert registry.db.get_skill_registry("review") is None


def test_owner_mismatch_rejected_before_lock_or_database(registry):
    with pytest.raises(snapshot._SnapshotError, match="unavailable"):
        snapshot.load_skill_run_snapshot(
            user_id=43,
            db_path=registry.base_path / "ChaChaNotes.db",
            name="review",
            resolver=_approved(registry),
            deadline=time.monotonic() + 1,
        )
    assert not registry.trash_lock_path.exists()


def test_snapshot_expired_before_open_never_acquires_lock(registry):
    with pytest.raises(snapshot._SnapshotError, match="unavailable"):
        _load(registry, _approved(registry), seconds=-1)
    assert not registry.trash_lock_path.exists()


@pytest.mark.parametrize("versioned", [True, False])
def test_unresolved_replacement_does_not_advance_registry(registry, versioned):
    _load(registry, _approved(registry))
    before = registry.db.get_skill_registry("review")
    backup = registry.skills_dir / (".replacing-" + before["uuid"] + (".v1" if versioned else ""))
    active = registry.skills_dir / "review"
    active.rename(backup)
    active.mkdir()
    raw = _document("context: fork", "pending replacement")
    (active / "SKILL.md").write_bytes(raw)
    with pytest.raises(snapshot._SnapshotError, match="changed"):
        _load(registry, _approved(registry, raw))
    assert registry.db.get_skill_registry("review") == before
    assert (backup / "SKILL.md").read_bytes() == _VALID


def test_path_resolution_warning_omits_fallback_path(monkeypatch):
    from loguru import logger

    from tldw_Server_API.app.core.DB_Management import db_path_utils

    monkeypatch.delenv("USER_DB_BASE_DIR", raising=False)
    monkeypatch.delitem(db_path_utils.settings, "USER_DB_BASE_DIR", raising=False)
    messages = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        base = db_path_utils.DatabasePaths.resolve_user_db_base_dir()
    finally:
        logger.remove(sink)
    assert "USER_DB_BASE_DIR not configured" in "".join(messages)
    assert str(base) not in "".join(messages)


def test_failed_checkout_release_cannot_publish_capture(registry, monkeypatch):
    real_db = skill_execution.skill_execution_database

    @contextmanager
    def failed_release(*args, **kwargs):
        with real_db(*args, **kwargs) as db:
            yield db
        raise RuntimeError("private-release-detail")

    monkeypatch.setattr(skill_execution, "skill_execution_database", failed_release)
    with pytest.raises(snapshot._SnapshotError, match="^unavailable$"):
        _load(registry, _approved(registry))


@pytest.fixture
def owner_dir(tmp_path: Path) -> Path:
    if not (
        os.name == "posix"
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.scandir in os.supports_fd
        and os.stat in os.supports_follow_symlinks
        and all(hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
    ):
        pytest.skip("Descriptor-relative no-follow capture is unavailable")
    owner = tmp_path.resolve() / "42"
    skill = owner / "skills" / "review"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_bytes(_VALID)
    return owner


def test_capture_returns_immutable_evidence_for_one_regular_file(owner_dir: Path) -> None:
    with snapshot._capture_execution_skill(owner_dir, "review") as captured:
        assert captured.raw_bytes == _VALID
        assert captured.file_hash == hashlib.sha256(_VALID).hexdigest()
        assert captured.parsed.name == "review"
        assert captured.parsed.context == "fork"
        assert captured.parsed.content == "Summarize the record."
        captured.revalidate()
        with pytest.raises(FrozenInstanceError):
            captured.parsed.content = "Different instructions"


@pytest.mark.parametrize(
    "header",
    [
        "- context: fork",
        "name: review",
        "context: true",
        "context: Fork",
        "context: fork\nname: 42",
        "context: fork\nname: other",
        "context: fork\ndescription: 42",
        "context: fork\ndescription: 2026-12-10",
        "context: fork\nargument_hint: [text]",
        'context: fork\nuser-invocable: "false"',
        "context: fork\nuser-invocable: off",
        "context: fork\nuser-invocable: null",
        "context: fork\ndisable-model-invocation: 1",
        "context: fork\nallowed-tools: Read, List",
        "context: fork\nallowed-tools: {read: true}",
        "context: fork\nallowed-tools: [null]",
        "context: fork\nmodel: 42",
        "context: fork\ncontext: inline",
        "context: fork\nargument-hint: one\nargument_hint: two",
        "context: fork\nuser-invocable: true\nuser_invocable: true",
        "context: fork\nunknown: value",
        "context: &mode fork",
        "context: *mode",
        "context: fork\n<<: {name: review}",
        "context: !!str fork",
        "context: [fork",
    ],
)
def test_structurally_invalid_frontmatter_is_not_found(header: str) -> None:
    with pytest.raises(snapshot._SnapshotError) as error:
        snapshot._parse_execution_skill(_document(header), "review")

    assert error.value.reason == snapshot._SnapshotFailure.NOT_FOUND


def test_well_typed_ineligible_fields_remain_available_for_visibility_checks() -> None:
    raw = _document(
        "name: null\n"
        "description: '42'\n"
        "argument_hint: 'prompt'\n"
        "context: inline\n"
        "user-invocable: false\n"
        "disable_model_invocation: true\n"
        "allowed-tools: [Read]\n"
        "model: configured"
    )
    parsed = snapshot._parse_execution_skill(raw, "review")

    assert (
        parsed.name,
        parsed.description,
        parsed.argument_hint,
        parsed.context,
        parsed.user_invocable,
        parsed.disable_model_invocation,
        parsed.allowed_tools,
        parsed.model,
    ) == ("review", "42", "prompt", "inline", False, True, ("Read",), "configured")


@pytest.mark.parametrize(
    "raw",
    [
        _VALID + b"\xff",
        _VALID + b"\xed\xa0\x80",
        _VALID + b"\x00",
        _VALID + "\u0085".encode(),
        _document(r"context: fork" "\n" r'description: "\uD800"'),
        _document(r"context: fork" "\n" r'argument-hint: "\u009F"'),
        _document(r"context: fork" "\n" r'description: "\U00110000"'),
        _document(r"context: fork" "\n" r'description: "\UFFFFFFFF"'),
    ],
)
def test_invalid_utf8_and_controls_are_not_found(raw: bytes) -> None:
    with pytest.raises(snapshot._SnapshotError) as error:
        snapshot._parse_execution_skill(raw, "review")

    assert error.value.reason == snapshot._SnapshotFailure.NOT_FOUND


@given(st.text(alphabet=st.characters(categories=("L", "N", "P", "S")), max_size=160))
def test_parse_preserves_utf8_instruction_content(text: str) -> None:
    content = f"Before\t{text}\r\nAfter"
    parsed = snapshot._parse_execution_skill(_document("context: fork", content), "review")

    assert parsed.content == content


@pytest.mark.parametrize("overflow", [0, 1])
def test_frontmatter_byte_limit_counts_utf8_bytes_in_comments(overflow: int) -> None:
    header = "context: fork\n# " + "\u00e9" * 8183 + " " * (1 + overflow)
    assert len(header.encode()) + 1 == 16_384 + overflow
    if overflow:
        with pytest.raises(snapshot._SnapshotError, match="not_found"):
            snapshot._parse_execution_skill(_document(header), "review")
    else:
        assert snapshot._parse_execution_skill(_document(header), "review").context == "fork"


@pytest.mark.parametrize("tool_count", [59, 60])
def test_frontmatter_node_limit_counts_keys_and_sequence_members(tool_count: int) -> None:
    raw = _document("context: fork\nallowed-tools: [" + ", ".join(["Read"] * tool_count) + "]")
    if tool_count == 60:
        with pytest.raises(snapshot._SnapshotError, match="not_found"):
            snapshot._parse_execution_skill(raw, "review")
    else:
        assert snapshot._parse_execution_skill(raw, "review").allowed_tools == ("Read",) * 59


def test_frontmatter_depth_limit_applies_before_composition() -> None:
    snapshot._check_yaml_budget("allowed-tools: [[[Read]]]")
    with pytest.raises(snapshot._SnapshotError, match="not_found"):
        snapshot._check_yaml_budget("allowed-tools: [[[[Read]]]]")


def test_extra_entry_prevents_opening_main_or_supporting_file(owner_dir: Path, monkeypatch) -> None:
    (owner_dir / "skills" / "review" / ".extra").write_text("unused", encoding="utf-8")
    opened = []
    real_open = os.open

    def observe_open(path, *args, **kwargs):
        opened.append(path)
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", observe_open)
        patch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, observe_open})
        with pytest.raises(snapshot._SnapshotError, match="not_found"):
            with snapshot._capture_execution_skill(owner_dir, "review"):
                pytest.fail("An extra entry must make the bundle invisible")

    assert not {"SKILL.md", ".extra"}.intersection(opened)


@pytest.mark.parametrize("entry", ["absent", "directory", "symlink", "fifo"])
def test_missing_or_non_regular_main_is_not_found(owner_dir: Path, entry: str) -> None:
    main = owner_dir / "skills" / "review" / "SKILL.md"
    main.unlink()
    if entry == "directory":
        main.mkdir()
    elif entry == "symlink":
        neutral_file = owner_dir / "fixture.md"
        neutral_file.write_bytes(_VALID)
        main.symlink_to(neutral_file)
    elif entry == "fifo":
        os.mkfifo(main)

    with pytest.raises(snapshot._SnapshotError, match="not_found"):
        with snapshot._capture_execution_skill(owner_dir, "review"):
            pytest.fail("The selected main file is not a regular file")


@pytest.mark.parametrize("component", ["owner", "skills", "review"])
def test_no_symlinked_directory_components(owner_dir: Path, component: str) -> None:
    path = {"owner": owner_dir, "skills": owner_dir / "skills", "review": owner_dir / "skills" / "review"}[component]
    original = path.with_name("fixture-directory")
    path.rename(original)
    path.symlink_to(original, target_is_directory=True)

    with pytest.raises(snapshot._SnapshotError, match="not_found"):
        with snapshot._capture_execution_skill(owner_dir, "review"):
            pytest.fail("A linked directory must not supply executable bytes")


def test_case_folded_lookup_does_not_prove_directory_spelling(owner_dir: Path, monkeypatch) -> None:
    directory = owner_dir / "skills" / "review"
    intermediate = directory.with_name("different")
    directory.rename(intermediate)
    intermediate.rename(directory.with_name("Review"))
    real_open, real_stat = os.open, os.stat

    def case_folded_open(path, *args, **kwargs):
        return real_open("Review" if path == "review" else path, *args, **kwargs)

    def case_folded_stat(path, *args, **kwargs):
        return real_stat("Review" if path == "review" else path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", case_folded_open)
        patch.setattr(os, "stat", case_folded_stat)
        patch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, case_folded_open, case_folded_stat})
        patch.setattr(os, "supports_follow_symlinks", {*os.supports_follow_symlinks, case_folded_stat})
        with pytest.raises(snapshot._SnapshotError, match="not_found"):
            with snapshot._capture_execution_skill(owner_dir, "review"):
                pytest.fail("The directory name must match exactly")


@pytest.mark.parametrize(
    ("name_at", "inode", "reason", "expected_reads"),
    [
        (4_096, 7, None, 4_096),
        (4_097, 7, snapshot._SnapshotFailure.NOT_FOUND, 4_096),
        (1, 8, snapshot._SnapshotFailure.CHANGED, 1),
    ],
)
def test_exact_name_proof_is_bounded_and_matches_the_held_inode(name_at, inode, reason, expected_reads, monkeypatch):
    consumed = 0

    def entries():
        nonlocal consumed
        for index in range(1, name_at + 1):
            consumed += 1
            yield SimpleNamespace(name="review" if index == name_at else "other", inode=lambda: inode)

    @contextmanager
    def scandir(_fd):
        yield entries()

    monkeypatch.setattr(os, "scandir", scandir)
    if reason is None:
        snapshot._require_exact_skill_entry(0, "review", 7, snapshot._SnapshotFailure.NOT_FOUND)
    else:
        with pytest.raises(snapshot._SnapshotError, match=reason.value):
            snapshot._require_exact_skill_entry(0, "review", 7, snapshot._SnapshotFailure.NOT_FOUND)

    assert consumed == expected_reads


def test_permission_denial_does_not_reveal_skill_existence(owner_dir: Path, monkeypatch) -> None:
    real_open = os.open

    def deny_open(path, *args, **kwargs):
        if path == "SKILL.md":
            raise PermissionError(errno.EACCES, "private capture failure")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", deny_open)
        patch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, deny_open})
        with pytest.raises(snapshot._SnapshotError, match="^not_found$"):
            with snapshot._capture_execution_skill(owner_dir, "review"):
                pytest.fail("An unreadable Skill cannot be visible")


def test_capture_accepts_exact_main_file_limit(owner_dir: Path) -> None:
    main = owner_dir / "skills" / "review" / "SKILL.md"
    main.write_bytes(_VALID + b"A" * (500_000 - len(_VALID)))

    with snapshot._capture_execution_skill(owner_dir, "review") as captured:
        assert len(captured.raw_bytes) == 500_000


def test_read_budget_holds_when_initial_size_is_small(owner_dir: Path, monkeypatch) -> None:
    main = owner_dir / "skills" / "review" / "SKILL.md"
    requested = []
    real_read = os.read

    def observe_read(fd: int, size: int) -> bytes:
        if not requested:
            with main.open("ab") as handle:
                handle.write(b"A" * 500_001)
        requested.append(size)
        return real_read(fd, size)

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", observe_read)
        with pytest.raises(snapshot._SnapshotError, match="changed"):
            with snapshot._capture_execution_skill(owner_dir, "review"):
                pytest.fail("The grown file exceeds the read limit")

    assert sum(requested) == 500_001


def test_parse_failure_rechecks_whether_file_changed_during_read(owner_dir: Path, monkeypatch) -> None:
    main = owner_dir / "skills" / "review" / "SKILL.md"
    real_read = os.read
    changed = False

    def read_changed_file(fd: int, size: int) -> bytes:
        nonlocal changed
        if not changed:
            changed = True
            main.write_bytes(_VALID.replace(b"record", b"\x00ecord"))
        return real_read(fd, size)

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", read_changed_file)
        with pytest.raises(snapshot._SnapshotError, match="changed"):
            with snapshot._capture_execution_skill(owner_dir, "review"):
                pytest.fail("A concurrently changed file cannot be captured")


@pytest.mark.parametrize("valid", [True, False])
def test_close_failure_is_sanitized_and_other_descriptors_are_released(
    owner_dir: Path, monkeypatch, valid: bool
) -> None:
    main = owner_dir / "skills" / "review" / "SKILL.md"
    if not valid:
        main.write_bytes(_document("context: invalid"))
    file_stat = main.stat()
    opened = set()
    real_open, real_close = os.open, os.close

    def record_open(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        opened.add(fd)
        return fd

    def fail_file_close(fd: int) -> None:
        fd_stat = os.fstat(fd)
        is_main = (fd_stat.st_dev, fd_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino)
        real_close(fd)
        opened.discard(fd)
        if is_main:
            raise OSError(errno.EIO, "private descriptor failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", record_open)
        patch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, record_open})
        patch.setattr(os, "close", fail_file_close)
        with pytest.raises(snapshot._SnapshotError) as error:
            with snapshot._capture_execution_skill(owner_dir, "review"):
                pass

    expected = snapshot._SnapshotFailure.UNAVAILABLE if valid else snapshot._SnapshotFailure.NOT_FOUND
    assert error.value.reason is expected
    assert str(error.value) == expected.value
    if not valid:
        assert error.value.__notes__ == ["Skill snapshot descriptor release failed"]
    assert not opened


@pytest.mark.parametrize("change", ["extra-entry", "new-main", "same-file", "new-directory", "new-owner"])
def test_revalidation_detects_changes_to_captured_evidence(owner_dir: Path, change: str) -> None:
    directory = owner_dir / "skills" / "review"
    main = directory / "SKILL.md"
    with snapshot._capture_execution_skill(owner_dir, "review") as captured:
        if change == "extra-entry":
            (directory / "extra.md").write_text("unused", encoding="utf-8")
        elif change == "new-main":
            replacement = directory / "replacement.md"
            replacement.write_bytes(_VALID)
            replacement.replace(main)
        elif change == "same-file":
            main.write_bytes(_VALID.replace(b"record", b"result"))
            os.utime(main, ns=(main.stat().st_atime_ns, main.stat().st_mtime_ns + 1_000_000))
        elif change == "new-directory":
            directory.rename(directory.with_name("previous"))
            directory.mkdir()
            main.write_bytes(_VALID)
        else:
            owner_dir.rename(owner_dir.with_name("previous"))
            directory.mkdir(parents=True)
            main.write_bytes(_VALID)

        with pytest.raises(snapshot._SnapshotError, match="changed"):
            captured.revalidate()


def test_revalidation_cannot_use_closed_descriptors(owner_dir: Path) -> None:
    with snapshot._capture_execution_skill(owner_dir, "review") as captured:
        captured.revalidate()

    with pytest.raises(snapshot._SnapshotError, match="unavailable"):
        captured.revalidate()


def test_unsupported_platform_returns_unavailable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(os, "supports_fd", set())
    with pytest.raises(snapshot._SnapshotError, match="unavailable"):
        with snapshot._capture_execution_skill(tmp_path, "review"):
            pytest.fail("There must be no path-based fallback")
