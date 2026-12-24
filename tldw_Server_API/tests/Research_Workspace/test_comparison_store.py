"""Private comparison storage exercised with native workspaces and real database transactions (ADR-360)."""

import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management import DB_Backups
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import (
    InvalidReview,
    Passage,
    ReviewConflict,
    ReviewUnavailable,
    Source,
    digest,
)
from tldw_Server_API.app.core.Research_Workspace.disagreements import (
    DIMENSIONS,
    NOT_APPLICABLE,
    Position,
    Scope,
    Wording,
)
from tldw_Server_API.app.core.Research_Workspace.structured_drafts import (
    Attempt,
    Coverage,
    Dismiss,
    Extraction,
    Manifest,
    Merge,
    PositionRef,
    Relabel,
    Request,
    Search,
    SettlementNote,
    Split,
    Undo,
    Version,
)
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import (
    migrated_runtime,  # noqa: F401 -- pytest fixture
)
from tldw_Server_API.tests.Research_Workspace.test_claim_review_store import CARD, _scope

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

QUESTION = "How did output change?"
MARKER = "PRIVATE-MARKER"
TABLES = ("heads", "operations", "runs", "versions", "candidates")
IDS = ("a", "b", "c")


def _create(db):
    native = db.workspace_store
    native.upsert_workspace("real", "Research")
    for number, key in enumerate(IDS, 1):
        native.add_workspace_source("real", {"id": key, "media_id": number, "selected": True})
    native.add_workspace_artifact("real", CARD)


@contextmanager
def _open(path, backend=None):
    with _scope():
        db = CharactersRAGDB(path, "101", backend=backend)
        try:
            _create(db)
            yield db
        finally:
            db.close_all_connections()


@pytest.fixture(params=["sqlite", "postgres"])
def library(request, tmp_path):
    backend = request.getfixturevalue("migrated_runtime").backend if request.param == "postgres" else None
    with _open(tmp_path / "library.db", backend) as db:
        yield db


@pytest.fixture
def local(tmp_path):
    """Rules that do not depend on the engine need only one."""
    with _open(tmp_path / "library.db") as db:
        yield db


def _manifest(**changes):
    sources = tuple(Source(key, 1, n, f"media-{key}", "v1", digest(key)) for n, key in enumerate(IDS, 1))
    fields = {"coverage": tuple(Coverage(key, "usable") for key in IDS), "policy_digest": digest("policy")}
    return Manifest(**{"workspace_id": "real", "sources": sources, **fields, **changes})


def _request(**changes):
    return replace(Request(QUESTION, Scope(measure="tasks per hour"), _manifest()), **changes)


def _position(source, direction, population="experienced staff"):
    ref = Passage(source, 0, 9, digest("a passage"))
    return Position(
        id=str(uuid4()),
        source_id=source,
        proposition=QUESTION,
        assertion=f"Output {direction} {MARKER}.",
        direction=direction,
        scope=replace(Scope(*(["same"] * len(DIMENSIONS))), population=population),
        status="verified",
        passages=(ref,),
        scope_passages=tuple((name, (ref,)) for name in DIMENSIONS),
    )


def _extraction():
    """A and C oppose each other. B studied someone else."""
    positions = (_position("a", "increase"), _position("b", "decrease", "trainees"), _position("c", "decrease"))
    others = tuple(tuple(sorted((positions[1].id, positions[n].id))) for n in (0, 2))
    return Extraction(
        positions,
        tuple(Search(key, "found") for key in IDS),
        tuple(Wording(ids, different=("population",)) for ids in others),
    )


def _staged(store, request=None, extraction=None, target=None):
    request = request or _request()
    op = store.reserve("real", request, operation_id=str(uuid4()), target=target)
    attempt = Attempt(str(uuid4()), str(uuid4()), digest("completion"))
    op = store.bind(op, attempt.job_uuid)
    return op, store.stage(op, attempt, extraction or _extraction(), request.manifest)


def _installed(store, **options):
    op, done = _staged(store, **options)
    store.install(op, done, _manifest())
    return store.read("real", op.comparison_id, _manifest())


def _why(**fields):
    return {"operation_id": str(uuid4()), "reason": f"because {MARKER}", **fields}


def _split(draft):
    (group,) = draft.groups
    a, b, c = group.position_ids
    return Split(group_id=group.id, parts=((a, c), (b,)), **_why())


def _rows(db):
    with db.transaction() as conn:
        return {
            t: conn.execute(f"SELECT COUNT(*) AS n FROM workspace_comparison_{t}").fetchone()["n"]  # nosec B608
            for t in TABLES
        }


# Corrections


def test_correction_receipt_and_undo(library):
    store = library.workspace_store.comparisons
    draft = _installed(store)
    edit = _split(draft)
    first = store.apply(draft, edit, _manifest())
    assert store.apply(draft, edit, _manifest()) == first
    with pytest.raises(ReviewConflict):
        store.apply(draft, replace(edit, reason="different intent"), _manifest())
    changed = store.read(draft.workspace_id, draft.comparison_id, _manifest())
    assert changed.revision == draft.revision + 1 == first.revision
    assert changed.machine == draft.machine
    assert [len(g.position_ids) for g in changed.groups] == [2, 1]
    assert not {g.id for g in changed.groups} & {g.id for g in draft.groups}
    undo = changed.undo_command(first.event_id, operation_id=str(uuid4()), reason="Restore grouping")
    store.apply(changed, undo, _manifest())
    restored = store.read(draft.workspace_id, draft.comparison_id, _manifest())
    assert restored.groups == draft.groups and restored.revision == draft.revision + 2
    # The first receipt still answers an exact retry, long after the head moved on.
    assert store.apply(draft, edit, _manifest()) == first
    history = store.history("real", draft.comparison_id, _manifest())
    assert [(e["kind"], e["actor"]) for e in history] == [("install", "101"), ("split", "101"), ("undo", "101")]
    assert history[1]["reason"] == edit.reason and history[2]["target_event_id"] == first.event_id


def test_each_correction_changes_only_the_reviewer_view(local):
    store = local.workspace_store.comparisons
    draft = _installed(store)
    conflict = next(r for r in draft.machine.relations if r.label == "direct_conflict")

    def apply(edit):
        store.apply(store.read("real", draft.comparison_id, _manifest()), edit, _manifest())
        return store.read("real", draft.comparison_id, _manifest())

    now = apply(_split(draft))
    now = apply(Relabel(position_ids=conflict.position_ids, label="context_difference", **_why()))
    assert now.label(conflict) == "context_difference"
    # The machine's label, tags and missing scope stay beside the correction.
    assert conflict in now.machine.relations
    now = apply(SettlementNote(text="A larger trial.", operation_id=str(uuid4())))
    assert (now.note.text, now.note.actor) == ("A larger trial.", "101")
    now = apply(Dismiss(group_id=now.groups[1].id, **_why()))
    assert [g.dismissed for g in now.groups] == [False, True]
    # A dismissed group must be brought back before it can be changed.
    with pytest.raises(InvalidReview):
        apply(Merge(group_ids=tuple(g.id for g in now.groups), **_why()))
    now = apply(now.undo_command(now.undo_event_id, operation_id=str(uuid4()), reason="Keep it"))
    now = apply(Merge(group_ids=tuple(g.id for g in now.groups), **_why()))
    (group,) = now.groups
    assert set(group.position_ids) == set(draft.groups[0].position_ids) and group.id != draft.groups[0].id
    assert now.machine == draft.machine and now.machine.groups == draft.groups
    assert now.label(conflict) == "context_difference" and now.note.text == "A larger trial."


def test_undo_walks_back_one_applicable_edit_at_a_time(local):
    store = local.workspace_store.comparisons
    draft = _installed(store)
    first = store.apply(draft, _split(draft), _manifest())
    now = store.read("real", draft.comparison_id, _manifest())
    second = store.apply(now, Dismiss(group_id=now.groups[0].id, **_why()), _manifest())
    install = store.history("real", draft.comparison_id, _manifest())[0]["event_id"]
    now = store.read("real", draft.comparison_id, _manifest())
    for wrong in (first.event_id, install, str(uuid4())):
        with pytest.raises(InvalidReview):
            store.apply(now, Undo(event_id=wrong, **_why()), _manifest())
    for event in (second.event_id, first.event_id):
        now = store.read("real", draft.comparison_id, _manifest())
        assert now.undo_event_id == event
        store.apply(now, now.undo_command(event, **_why()), _manifest())
    now = store.read("real", draft.comparison_id, _manifest())
    assert now.undo_event_id is None and now.groups == draft.groups


def _bad_edits(draft):
    (group,) = draft.groups
    a, b, c = group.position_ids
    pair = draft.machine.relations[0].position_ids
    other = str(uuid4())
    return {
        "no reason": lambda: Dismiss(group_id=group.id, operation_id=str(uuid4()), reason="  "),
        "long reason": lambda: Dismiss(group_id=group.id, operation_id=str(uuid4()), reason="x" * 1001),
        "null byte": lambda: Dismiss(group_id=group.id, operation_id=str(uuid4()), reason="x\x00"),
        "operation id": lambda: Dismiss(group_id=group.id, operation_id="1", reason="x"),
        "foreign group": lambda: Dismiss(group_id=other, **_why()),
        "one part": lambda: Split(group_id=group.id, parts=((a, b, c),), **_why()),
        "empty part": lambda: Split(group_id=group.id, parts=((a, b, c), ()), **_why()),
        "missing position": lambda: Split(group_id=group.id, parts=((a,), (b,)), **_why()),
        "repeated position": lambda: Split(group_id=group.id, parts=((a, b), (b, c)), **_why()),
        "foreign position": lambda: Split(group_id=group.id, parts=((a, b, c), (other,)), **_why()),
        "one merge": lambda: Merge(group_ids=(group.id,), **_why()),
        "same merge": lambda: Merge(group_ids=(group.id, group.id), **_why()),
        "foreign merge": lambda: Merge(group_ids=(group.id, other), **_why()),
        "foreign pair": lambda: Relabel(position_ids=(a, other), label="agreement", **_why()),
        "unknown label": lambda: Relabel(position_ids=pair, label="refuted", **_why()),
        "same label": lambda: Relabel(position_ids=pair, label=draft.machine.relations[0].label, **_why()),
        "null note": lambda: SettlementNote(text="a\x00", operation_id=str(uuid4())),
        "long note": lambda: SettlementNote(text="x" * 2001, operation_id=str(uuid4())),
    }


def test_invalid_corrections_change_nothing(local):
    store = local.workspace_store.comparisons
    draft = _installed(store)
    before = _rows(local)
    for name, build in _bad_edits(draft).items():
        with pytest.raises(ValueError):  # InvalidReview and Pydantic's own error are both ValueErrors.
            store.apply(draft, build(), _manifest())
            pytest.fail(name)
    assert store.read("real", draft.comparison_id, _manifest()) == draft and _rows(local) == before
    with pytest.raises((TypeError, ValueError)):
        SettlementNote(text="mine", operation_id=str(uuid4()), actor="202")


def test_a_failed_write_leaves_no_trace_and_only_one_writer_wins(library, monkeypatch, tmp_path):
    store = library.workspace_store.comparisons
    draft = _installed(store)
    edit, before = _split(draft), _rows(library)
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("failed before head advance")

        patch.setattr(type(store), "_advance", staticmethod(fail))
        with pytest.raises(RuntimeError, match="failed before head advance"):
            store.apply(draft, edit, _manifest())
    assert _rows(library) == before and store.read("real", draft.comparison_id, _manifest()) == draft

    # A correction races a finished recheck, each on its own connection.
    op, done = _staged(store, target=draft)
    backend = library.backend if library.backend_type.value == "postgresql" else None
    second = CharactersRAGDB(tmp_path / "library.db", "101", backend=backend)
    barrier = Barrier(2)

    def write(db, action):
        with _scope():
            barrier.wait(timeout=30)
            try:
                return action(db.workspace_store.comparisons)
            except ReviewConflict:
                return None

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            actions = (lambda s: s.apply(draft, edit, _manifest()), lambda s: s.install(op, done, _manifest()))
            outcomes = list(pool.map(write, (library, second), actions))
    finally:
        second.close_connection()
    (winner,) = [o for o in outcomes if o]
    now = store.read("real", draft.comparison_id, _manifest())
    assert (now.revision, now.run_id) == (draft.revision + 1, winner.run_id)


def test_a_result_is_never_saved_beside_a_cancellation(library, tmp_path):
    """The cancellation is written first and committed while the worker saves."""
    store = library.workspace_store.comparisons
    op = store.reserve("real", _request(), operation_id=str(uuid4()))
    attempt = Attempt(str(uuid4()), str(uuid4()), digest("completion"))
    op = store.bind(op, attempt.job_uuid)
    backend = library.backend if library.backend_type.value == "postgresql" else None
    second = CharactersRAGDB(tmp_path / "library.db", "101", backend=backend)

    def save():
        with _scope():
            try:
                return second.workspace_store.comparisons.stage(op, attempt, _extraction(), _manifest())
            except ReviewConflict:
                return "refused"
            finally:
                second.close_connection()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with library.transaction() as conn:
            conn.execute("UPDATE workspace_comparison_operations SET failure_code='canceled'")
            saving = pool.submit(save)
            wait([saving], timeout=2)
        assert saving.result(timeout=60) == "refused"
    assert _rows(library)["candidates"] == 0


def test_a_request_that_never_got_a_job_is_forgotten_after_a_day(local):
    store = local.workspace_store.comparisons
    store.reserve("real", _request(), operation_id=str(uuid4()))
    kept = _installed(store)
    with local.transaction() as conn:
        conn.execute("UPDATE workspace_comparison_heads SET created_at='2026-01-01T00:00:00+00:00'")
    store.reserve("real", _request(), operation_id=str(uuid4()))
    assert _rows(local)["heads"] == 2
    assert store.read("real", kept.comparison_id, _manifest()) == kept


def test_the_owner_can_remove_a_note_that_a_new_run_kept(local):
    store = local.workspace_store.comparisons
    draft = _installed(store)
    store.apply(draft, SettlementNote(text="A larger trial.", operation_id=str(uuid4())), _manifest())
    draft = store.read("real", draft.comparison_id, _manifest())
    store.install(*_staged(store, target=draft), _manifest())
    draft = store.read("real", draft.comparison_id, _manifest())
    assert draft.note.text == "A larger trial."
    store.apply(draft, SettlementNote(text=" ", operation_id=str(uuid4())), _manifest())
    assert store.read("real", draft.comparison_id, _manifest()).note is None


# Installing results


def test_only_the_exact_finished_attempt_installs_once(local):
    store = local.workspace_store.comparisons
    op, done = _staged(store)
    with pytest.raises(ReviewConflict):
        store.read("real", op.comparison_id, _manifest())
    for wrong in (
        replace(done, job_uuid=str(uuid4())),
        replace(done, attempt_id=str(uuid4())),
        replace(done, completion_digest=digest("other")),
        replace(done, candidate_digest=digest("other")),
    ):
        with pytest.raises(ReviewConflict):
            store.install(op, wrong, _manifest())
    receipt = store.install(op, done, _manifest())
    assert store.install(op, done, _manifest()) == receipt
    with pytest.raises(ReviewConflict):
        store.install(op, replace(done, attempt_id=str(uuid4())), _manifest())
    assert _rows(local) == {"heads": 1, "operations": 1, "runs": 1, "versions": 1, "candidates": 0}
    draft = store.read("real", op.comparison_id, _manifest())
    assert sorted(r.label for r in draft.machine.relations) == [
        "context_difference",
        "context_difference",
        "direct_conflict",
    ]
    assert draft.machine.request == _request()


def test_a_request_replays_and_an_operation_id_has_one_meaning(local):
    store = local.workspace_store.comparisons
    key = str(uuid4())
    op = store.reserve("real", _request(), operation_id=key)
    assert store.reserve("real", _request(), operation_id=key) == op
    for other in (
        _request(question="Different?"),
        _request(scope=Scope(measure="hours")),
        _request(manifest=_manifest(policy_digest=digest("other"))),
    ):
        with pytest.raises(ReviewConflict):
            store.reserve("real", other, operation_id=key)
    assert store.lookup("real", key) == op and store.lookup("real", str(uuid4())) is None
    bound = store.bind(op, str(uuid4()))
    assert store.bind(op, bound.job_uuid) == bound
    with pytest.raises(ReviewConflict):
        store.bind(op, str(uuid4()))
    draft = _installed(store)
    with pytest.raises(ReviewConflict):
        store.apply(draft, replace(_split(draft), operation_id=key), _manifest())


def test_spacing_in_the_question_does_not_matter(local):
    """The findings answer the question with single spaces, so the request must hold the same text."""
    draft = _installed(local.workspace_store.comparisons, request=_request(question=" How did  output\nchange? "))
    assert draft.machine.request.question == QUESTION


def test_staging_the_same_attempt_again_returns_the_same_result(local):
    store = local.workspace_store.comparisons
    request, found = _request(), _extraction()
    op, done = _staged(store, request, found)
    attempt = Attempt(done.job_uuid, done.attempt_id, done.completion_digest)
    assert store.stage(op, attempt, found, request.manifest) == done
    with pytest.raises(ReviewConflict):
        store.stage(op, attempt, _extraction(), request.manifest)
    store.install(op, done, _manifest())


def _relinked(db):
    """What a fresh selection resolves to once the links have new versions."""
    versions = {row["id"]: row["version"] for row in db.workspace_store.list_workspace_sources("real")}
    sources = tuple(replace(s, association_version=versions[s.source_id]) for s in _manifest().sources)
    assert sources != _manifest().sources
    return _manifest(sources=sources)


@pytest.mark.parametrize("change", ["select another", "same selection", "review", "reorder"])
def test_arranging_sources_keeps_a_comparison_and_its_pending_run(local, change):
    native = local.workspace_store
    store = native.comparisons
    draft = _installed(store)
    key, target = str(uuid4()), Version("real", draft.comparison_id, draft.revision)
    first = store.reserve("real", _request(), operation_id=key, target=target)
    op, done = _staged(store, target=draft)
    native.add_workspace_source("real", {"id": "d", "media_id": 4, "selected": False})
    {
        "select another": lambda: native.update_workspace_source_selection("real", selected_ids=[*IDS, "d"]),
        "same selection": lambda: native.update_workspace_source_selection("real", selected_ids=list(IDS)),
        "review": lambda: native.update_workspace_source_review_states("real", ["a"], "reviewed", "101"),
        "reorder": lambda: native.reorder_workspace_sources("real", ["d", *IDS]),
    }[change]()
    current = _relinked(local)
    assert store.read("real", draft.comparison_id, current) == draft
    assert store.reserve("real", _request(manifest=current), operation_id=key, target=target) == first
    store.install(op, done, current)
    assert store.read("real", draft.comparison_id, current).run_id != draft.run_id


def test_an_expired_or_changed_request_cannot_install(local, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import workspace_comparisons as module

    store = local.workspace_store.comparisons
    op, done = _staged(store)
    for current in (
        _manifest(policy_digest=digest("new policy")),
        _manifest(sources=(replace(_manifest().sources[0], content_digest=digest("new")), *_manifest().sources[1:])),
    ):
        with pytest.raises(ReviewConflict):
            store.install(op, done, current)

    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(timezone.utc) + timedelta(hours=25)

    with monkeypatch.context() as patch:
        patch.setattr(module, "datetime", Later)
        with pytest.raises(ReviewConflict):
            store.install(op, done, _manifest())
    store.install(op, done, _manifest())


def _without_population(position, gaps, value=None):
    rest = tuple(item for item in position.scope_passages if item[0] != "population")
    return replace(position, scope=replace(position.scope, population=value), scope_passages=rest, scope_gaps=gaps)


def _broken(extraction):
    first, *rest = extraction.positions
    foreign = Passage("b", 0, 9, digest("a passage"))
    return {
        "foreign source": (replace(first, source_id="z"), *rest),
        "borrowed passage": (replace(first, passages=(foreign,)), *rest),
        "borrowed scope": (replace(first, scope_passages=(("population", (foreign,)),)), *rest),
        "unknown dimension": (replace(first, scope_passages=(("color", first.passages),)), *rest),
        "scope without value": (replace(first, scope=replace(first.scope, population=None)), *rest),
        "scope without passage": (replace(first, scope_passages=first.scope_passages[1:]), *rest),
        "unexplained gap": (_without_population(first, ()), *rest),
        "unknown gap": (_without_population(first, (("population", "whatever"),)), *rest),
        "gap for a known value": (replace(first, scope_gaps=(("population", "not_stated"),)), *rest),
        "not the owner's choice": (_without_population(first, (), NOT_APPLICABLE), *rest),
        "repeated id": (first, replace(rest[0], id=first.id)),
        "other question": (replace(first, proposition="Something else?"), *rest),
        "unknown direction": (replace(first, direction="sideways"), *rest),
        "unknown status": (replace(first, status="approved"), *rest),
        "backward range": (replace(first, passages=(replace(first.passages[0], start=9, end=9),)), *rest),
    }


def test_malformed_results_are_never_staged(local):
    store = local.workspace_store.comparisons
    good = _extraction()
    broken = {name: replace(good, positions=positions) for name, positions in _broken(good).items()}
    broken["missing search"] = replace(good, searches=good.searches[:2])
    pair = good.wordings[0]
    broken["wording of an unknown finding"] = replace(good, wordings=(replace(pair, position_ids=("x", "y")),))
    broken["wording asked twice"] = replace(good, wordings=(pair, pair))
    broken["wording in the wrong order"] = replace(
        good, wordings=(replace(pair, position_ids=pair.position_ids[::-1]),)
    )
    broken["wording of an unknown detail"] = replace(good, wordings=(replace(pair, same=("mood",)),))
    broken["wording with two answers"] = replace(good, wordings=(replace(pair, same=pair.different),))
    broken["silent with findings"] = replace(good, searches=(Search("a", "no_position"), *good.searches[1:]))
    for name, extraction in broken.items():
        with pytest.raises(InvalidReview):
            _staged(store, extraction=extraction)
            pytest.fail(name)
    assert _rows(local)["candidates"] == 0
    explained = _without_population(good.positions[0], (("population", "not_checked"),))
    draft = _installed(store, extraction=replace(good, positions=(explained, *good.positions[1:])))
    assert draft.machine.extraction.positions[0].scope_gaps == (("population", "not_checked"),)


def test_a_result_from_before_the_wording_verdicts_still_opens(local):
    draft = _installed(local.workspace_store.comparisons)
    with local.transaction() as conn:
        row = conn.execute("SELECT run_id, body_json FROM workspace_comparison_runs").fetchone()
        body = json.loads(row["body_json"])
        assert len(body["extraction"].pop("wordings")) == 2
        assert [relation.pop("settled") for relation in body["relations"]] == [[]] * 3
        raw = json.dumps(body)
        conn.execute("UPDATE workspace_comparison_runs SET body_json = ?, body_digest = ?", (raw, digest(raw)))
    old = local.workspace_store.comparisons.read("real", draft.comparison_id, _manifest())
    assert old.machine.extraction.wordings == () and old.machine.relations == draft.machine.relations


def test_a_new_run_retires_old_groups_and_keeps_the_owners_note(local):
    store = local.workspace_store.comparisons
    draft = _installed(store)
    store.apply(draft, SettlementNote(text="A larger trial.", operation_id=str(uuid4())), _manifest())
    old = store.read("real", draft.comparison_id, _manifest())
    op, done = _staged(store, target=old)
    assert store.read("real", draft.comparison_id, _manifest()) == old
    store.install(op, done, _manifest())
    new = store.read("real", draft.comparison_id, _manifest())
    assert new.run_id != old.run_id and new.revision == old.revision + 1
    assert not {g.id for g in new.groups} & {g.id for g in old.groups}
    assert new.note.text == "A larger trial." and new.undo_event_id is None
    with pytest.raises(ReviewConflict):
        _staged(store, target=old)
    changed = _staged(
        store,
        target=new,
        request=_request(question="Did output change?"),
        extraction=Extraction((), tuple(Search(k, "no_position") for k in IDS)),
    )
    store.install(*changed, _manifest())
    empty = store.read("real", draft.comparison_id, _manifest())
    assert empty.groups == () and empty.note is None


# Access


def test_changed_inputs_withhold_the_result_and_a_new_policy_only_marks_it(local):
    store = local.workspace_store.comparisons
    draft = _installed(store)
    assert not draft.outdated
    sources = _manifest().sources
    for current in (
        _manifest(sources=(replace(sources[0], content_digest=digest("new")), *sources[1:])),
        _manifest(sources=sources[:2], coverage=(*_manifest().coverage[:2], Coverage("c", "unavailable"))),
        _manifest(workspace_id="other"),
    ):
        with pytest.raises(ReviewConflict):
            store.read("real", draft.comparison_id, current)
        with pytest.raises(ReviewConflict):
            store.apply(draft, _split(draft), current)
    assert store.read("real", draft.comparison_id, _manifest(policy_digest=digest("new policy"))).outdated
    assert store.asked("real", draft.comparison_id).request.source_ids == IDS
    # An unrelated new source leaves the comparison alone. Removing one of its own does not.
    local.workspace_store.add_workspace_source("real", {"id": "d", "media_id": 4, "selected": True})
    assert store.read("real", draft.comparison_id, _manifest()) == draft
    local.workspace_store.delete_workspace_source("real", "c")
    with pytest.raises(ReviewConflict):
        store.read("real", draft.comparison_id, _manifest())


def test_opening_a_comparison_loads_only_the_view_it_shows(local):
    """Each version stores a whole view, so loading all of them would grow with every correction."""
    store = local.workspace_store.comparisons
    draft = _installed(store)
    for text in ("one", "two", "three"):
        note = SettlementNote(text=text, operation_id=str(uuid4()))
        store.apply(store.read("real", draft.comparison_id, _manifest()), note, _manifest())
    with local.transaction() as conn:
        key = (store._owner(), "real", draft.comparison_id)
        events = store._events(conn, key, draft.run_id)
        assert store._view(conn, key, events[-1]["revision"]).note.text == "three"
        assert store._view(conn, key, events[0]["revision"]).note is None
    assert len(events) == 4 and not any("view_json" in event for event in events)


def test_a_reference_needs_the_current_revision_and_a_visible_group(local):
    store = local.workspace_store.comparisons
    draft = _installed(store)
    (group,) = draft.groups
    ids = group.position_ids[:2]
    ref = PositionRef("real", draft.comparison_id, draft.revision, group.id, ids)
    assert [p.id for p in store.resolve_positions(ref, _manifest())] == list(ids)
    for wrong in (
        replace(ref, group_id=str(uuid4())),
        replace(ref, position_ids=(ids[0], str(uuid4()))),
        replace(ref, position_ids=()),
        replace(ref, position_ids=(ids[0], ids[0])),
    ):
        with pytest.raises(InvalidReview):
            store.resolve_positions(wrong, _manifest())
    store.apply(draft, Dismiss(group_id=group.id, **_why()), _manifest())
    with pytest.raises(ReviewConflict):
        store.resolve_positions(ref, _manifest())
    with pytest.raises(InvalidReview):
        store.resolve_positions(replace(ref, revision=ref.revision + 1), _manifest())


def test_deletion_closes_reads_and_a_late_result_cannot_recreate_the_comparison(library):
    native = library.workspace_store
    store = native.comparisons
    draft = _installed(store)
    op, done = _staged(store, target=draft)
    native.delete_workspace("real", native.get_workspace("real")["version"])
    for action in (
        lambda: store.read("real", draft.comparison_id, _manifest()),
        lambda: store.apply(draft, _split(draft), _manifest()),
        lambda: store.install(op, done, _manifest()),
        lambda: store.asked("real", draft.comparison_id),
    ):
        with pytest.raises(ReviewUnavailable):
            action()
    with library.transaction() as conn:
        row = conn.execute("SELECT run_id, revision FROM workspace_comparison_heads").fetchone()
        assert row["run_id"] is None and row["revision"] > draft.revision
    assert _rows(library)["candidates"] == 0
    native.hard_delete_workspace("real")
    assert set(_rows(library).values()) == {0}
    _create(library)
    for action in (
        lambda: store.read("real", draft.comparison_id, _manifest()),
        lambda: store.install(op, done, _manifest()),
        lambda: store.stage(op, Attempt(op.job_uuid, str(uuid4()), digest("x")), _extraction(), _manifest()),
    ):
        with pytest.raises(ReviewUnavailable):
            action()
    assert set(_rows(library).values()) == {0}


def test_owners_with_identical_ids_never_meet(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import workspace_comparisons as module

    ids = [uuid4() for _ in range(20)]
    drafts = []
    for owner in (101, 202):
        fresh = iter(ids)
        monkeypatch.setattr(module, "uuid4", lambda fresh=fresh: next(fresh))
        with _scope(owner):
            db = CharactersRAGDB(tmp_path / f"{owner}.db", str(owner))
            try:
                _create(db)
                store = db.workspace_store.comparisons
                drafts.append(_installed(store))
                with _scope(303), pytest.raises(ReviewUnavailable):
                    store.read("real", drafts[-1].comparison_id, _manifest())
                note = SettlementNote(text=f"Note by {owner}", operation_id=str(uuid4()))
                store.apply(drafts[-1], note, _manifest())
                assert store.read("real", drafts[-1].comparison_id, _manifest()).note.actor == str(owner)
            finally:
                db.close_all_connections()
    assert drafts[0].comparison_id == drafts[1].comparison_id


def test_postgres_forces_owner_policy_on_every_table(request, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import workspace_comparisons as module

    runtime = request.getfixturevalue("migrated_runtime")
    with _open(tmp_path / "pg.db", runtime.backend) as db:
        store = db.workspace_store.comparisons
        draft = _installed(store)
        _staged(store, target=draft)
        assert all(_rows(db).values())
        with _scope(202):
            other = CharactersRAGDB(tmp_path / "other.db", "202", backend=runtime.backend)
            assert not any(_rows(other).values())
            with pytest.raises(ReviewUnavailable):
                other.workspace_store.comparisons.read("real", draft.comparison_id, _manifest())
            # The same comparison and operation IDs under another owner are a different comparison.
            native = other.workspace_store
            native.upsert_workspace("theirs", "Research")
            for number, key in enumerate(IDS, 1):
                native.add_workspace_source("theirs", {"id": key, "media_id": number, "selected": True})
            asked = _request(manifest=_manifest(workspace_id="theirs"))
            with db.transaction() as conn, _scope():
                used = conn.execute("SELECT operation_id FROM workspace_comparison_operations").fetchone()
            with monkeypatch.context() as patch:
                patch.setattr(module, "uuid4", lambda: draft.comparison_id)
                op = native.comparisons.reserve("theirs", asked, operation_id=used["operation_id"])
            assert op.comparison_id == draft.comparison_id
            assert _rows(other) == {"heads": 1, "operations": 1, "runs": 0, "versions": 0, "candidates": 0}
        assert store.read("real", draft.comparison_id, _manifest()) == draft
        with runtime.admin.transaction() as conn:
            conn.execute("DROP POLICY workspace_comparison_tenant ON workspace_comparison_candidates")
        with pytest.raises(CharactersRAGDBError, match="policies are missing or changed"):
            CharactersRAGDB(tmp_path / "bad.db", "101", backend=runtime.backend)


# Nothing private leaves


def test_comparisons_stay_out_of_every_portable_surface_and_the_logs(local):
    from tldw_Server_API.app.core.DB_Management import research_studio_history

    lines = []
    sink = logger.add(lines.append, level="TRACE")
    try:
        native = local.workspace_store
        store = native.comparisons
        draft = _installed(store)
        edit = _split(draft)
        store.apply(draft, edit, _manifest())
        with pytest.raises(ReviewConflict):
            store.apply(draft, replace(edit, reason=f"other {MARKER}"), _manifest())
        native.add_workspace_artifact("real", {**CARD, "id": "plain", "version_metadata": {}})
        native.update_workspace_artifact("real", "plain", {"title": "Renamed"}, expected_version=1)
        portable = (
            native.read_workspace_clone_snapshot("real"),
            native.get_workspace("real"),
            native.list_workspace_artifacts("real"),
            native.list_workspace_artifact_versions("real", "plain"),
            research_studio_history.versions(local, "real", "plain", 2),
        )
    finally:
        logger.remove(sink)
    for text in (*map(repr, portable), "".join(map(str, lines))):
        assert MARKER not in text and draft.comparison_id not in text
    assert MARKER in repr(store.read("real", draft.comparison_id, _manifest()))


def _restore_sqlite(path, folder):
    DB_Backups.backup_sqlite_database_file(path, folder / "saved.db")
    result = DB_Backups.restore_single_db_backup(str(path), str(folder), "chacha", "saved.db")
    assert result.startswith("Database restored")


def _restore_postgres(request, folder):
    """Dump as the administrator and restore as the ordinary role a deployment uses, which owner policies bind."""
    config = request.getfixturevalue("pg_database_config")
    dump = DB_Backups.create_postgres_backup(
        SimpleNamespace(backend_type=BackendType.POSTGRESQL, config=config), str(folder), timeout_seconds=60
    )
    owner = request.getfixturevalue("pg_restricted_backend")
    assert DB_Backups.restore_postgres_backup(owner, dump, timeout_seconds=60) == "ok"
    return DatabaseBackendFactory.create_backend(owner.config)


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_a_restored_backup_needs_a_fresh_run(request, engine, tmp_path, monkeypatch):
    if engine == "postgres" and not all(map(shutil.which, ("pg_dump", "pg_restore", "psql"))):
        pytest.skip("PostgreSQL client tools are required")
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    folder = tmp_path / "backups"
    folder.mkdir()
    path = tmp_path / "library.db"
    backend = None
    if engine == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
    with _open(path, backend) as db:
        native = db.workspace_store
        draft = _installed(native.comparisons)
        (version,) = native.list_workspace_artifact_versions("real", "table")
        ledger = native.claim_reviews.enroll("real", "table", version["artifact_version_id"])
        with db.transaction() as conn:
            conn.execute("UPDATE workspace_claim_ledgers SET current_run_id = ?", ("saved-run",))
    if engine == "postgres":
        backend = _restore_postgres(request, folder)
    else:
        _restore_sqlite(path, folder)
    with _scope():
        db = CharactersRAGDB(path, "101", backend=backend)
        try:
            store = db.workspace_store.comparisons
            with pytest.raises(ReviewConflict):
                store.read("real", draft.comparison_id, _manifest())
            with db.transaction() as conn:
                review = conn.execute("SELECT current_run_id, revision FROM workspace_claim_ledgers").fetchone()
                head = conn.execute("SELECT revision FROM workspace_comparison_heads").fetchone()
            assert review["current_run_id"] is None and review["revision"] > ledger.revision
            again = _staged(store, target=Version("real", draft.comparison_id, head["revision"]))
            store.install(*again, _manifest())
            assert store.read("real", draft.comparison_id, _manifest()).machine
        finally:
            db.close_all_connections()


def test_edits_from_before_a_restore_never_apply_after_it(tmp_path, monkeypatch):
    """The restored revision numbers were used once already, by the history the restore replaced."""
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    folder, path = tmp_path / "backups", tmp_path / "library.db"
    folder.mkdir()
    with _open(path) as db:
        store = db.workspace_store.comparisons
        draft = _installed(store)
        DB_Backups.backup_sqlite_database_file(path, folder / "saved.db")
        for text in ("one", "two"):
            now = store.read("real", draft.comparison_id, _manifest())
            store.apply(now, SettlementNote(text=text, operation_id=str(uuid4())), _manifest())
        old_tab = store.read("real", draft.comparison_id, _manifest())
    assert DB_Backups.restore_single_db_backup(str(path), str(folder), "chacha", "saved.db").startswith("Database")
    with _scope():
        db = CharactersRAGDB(path, "101")
        try:
            store = db.workspace_store.comparisons
            with db.transaction() as conn:
                head = conn.execute("SELECT revision FROM workspace_comparison_heads").fetchone()
            again = Version("real", draft.comparison_id, head["revision"])
            store.install(*_staged(store, target=again), _manifest())
            with pytest.raises(ReviewConflict):
                store.apply(old_tab, SettlementNote(text="late", operation_id=str(uuid4())), _manifest())
        finally:
            db.close_all_connections()


def test_a_restore_that_cannot_close_checks_says_the_data_was_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    folder, path = tmp_path / "backups", tmp_path / "library.db"
    folder.mkdir()
    with _open(path) as db:
        _installed(db.workspace_store.comparisons)
    DB_Backups.backup_sqlite_database_file(path, folder / "saved.db")

    def busy(target):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(DB_Backups, "_close_checked_results", busy)
    result = DB_Backups.restore_single_db_backup(str(path), str(folder), "chacha", "saved.db")
    assert "data was restored" in result and "restore again" in result


def test_postgres_closes_restored_checks_in_any_schema(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        with backend.transaction() as conn:
            conn.execute("CREATE SCHEMA elsewhere")
            conn.execute("CREATE TABLE elsewhere.workspace_comparison_heads (run_id TEXT, revision BIGINT)")
            conn.execute("INSERT INTO elsewhere.workspace_comparison_heads VALUES ('saved', 3)")
        with backend.transaction() as conn:
            conn.execute(DB_Backups._close_checked_results_sql())
            row = conn.execute("SELECT run_id, revision FROM elsewhere.workspace_comparison_heads").fetchone()
        assert row["run_id"] is None and row["revision"] > 3
    finally:
        backend.get_pool().close_all()


# Schema


def test_sqlite_refuses_an_incomplete_schema(tmp_path):
    path = tmp_path / "library.db"
    with _open(path) as db, db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM workspace_comparison_heads").fetchone()[0] == 0
        conn.execute("DROP INDEX workspace_comparison_expiry")
    with _scope(), pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "101")


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_failed_upgrade_rolls_back_and_can_retry(request, engine, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import workspace_comparison_schema as schema
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    path = tmp_path / "before.db"

    def old_db(patch):
        patch.setattr(
            CharactersRAGDB, *(("_POSTGRES_SCHEMA_VERSION", 111) if backend else ("_CURRENT_SCHEMA_VERSION", 105))
        )
        return CharactersRAGDB(path, "101", backend=backend)

    def fail(*args):
        raise SchemaError("injected comparison migration failure")

    with _scope(), monkeypatch.context() as patch:
        old = old_db(patch)
        try:
            _create(old)
            # The comparison tables do not exist yet, so deleting a workspace must not touch them.
            old.workspace_store.upsert_workspace("spare", "Spare")
            old.workspace_store.delete_workspace("spare", old.workspace_store.get_workspace("spare")["version"])
        finally:
            old.close_connection()
    with _scope(), monkeypatch.context() as patch:
        patch.setattr(schema, "verify_" + engine, fail)
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(path, "101", backend=backend)
    with _scope(), monkeypatch.context() as patch:
        old = old_db(patch)
        try:
            with old.transaction() as conn:
                assert not old.backend.table_exists("workspace_comparison_heads", connection=conn)
        finally:
            old.close_connection()
    with _scope():
        db = CharactersRAGDB(path, "101", backend=backend)
        try:
            assert _installed(db.workspace_store.comparisons).groups
        finally:
            db.close_all_connections()
