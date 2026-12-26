"""Actual local publication/decision controls for durable merge survivors."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendManagedTransaction,
    BackendType,
    ConflictError,
    MergedKeywordIdentityConflict,
    TransactionContextManager,
)
from tldw_Server_API.app.core.Notes_Graph.suggestion_service import build_suggestion_decision_service
from tldw_Server_API.app.core.Sync.v2.notes_organization import organization_link_id
from tldw_Server_API.tests.Notes_Graph.integration import test_suggestion_acceptance as acceptance_fixture
from tldw_Server_API.tests.Notes_Graph.integration.test_suggestion_legacy_mutations import (
    local_product_db as local_product_db,
)

pytestmark = pytest.mark.integration

_LOCAL_ACCEPTANCE_BACKENDS = pytest.mark.parametrize(
    "local_product_db", ["sqlite", pytest.param("postgres-restricted", marks=pytest.mark.postgres)], indirect=True,
)


def _setup(db, monkeypatch):
    dataset = f"legacy:{db.client_id}"
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    source = db.get_keyword_by_id(db.add_keyword("Before merge"))
    target = db.get_keyword_by_id(db.add_keyword("Surviving keyword"))
    return dataset, source, target


def _merge(db, source, target):
    return db.merge_keywords(
        source_keyword_id=source["id"],
        target_keyword_id=target["id"],
        expected_source_version=source["version"],
        expected_target_version=target["version"],
    )


def _accept(db, dataset, suggestion_id, *, source_fingerprint=None):
    decisions = build_suggestion_decision_service(note_db=db, owner_user_id=db.client_id, dataset_id=dataset)
    assert decisions is not None
    decisions._clock = lambda: acceptance_fixture.NOW
    return decisions.accept(
        dataset_id=dataset,
        suggestion_id=suggestion_id,
        expected_revision=1,
        expected_source_fingerprint=source_fingerprint or acceptance_fixture._fingerprint(db, acceptance_fixture.SOURCE_ID),
        expected_target_fingerprint=None,
        idempotency_key=f"accept-{suggestion_id}",
    )


def test_pending_local_tag_follows_real_merge_at_acceptance(local_product_db, monkeypatch):
    db = local_product_db
    dataset, source, target = _setup(db, monkeypatch)
    acceptance_fixture._publish(
        db,
        suggestion_id="merge-pending",
        kind="tag",
        keyword_sync_id=source["sync_id"],
        normalized_tag="before merge",
        display_tag="Before merge",
    )
    _merge(db, source, target)
    result = _accept(db, dataset, "merge-pending")
    assert result.envelope["state"] == "accepted"
    assert [row["sync_id"] for row in db.get_keywords_for_note(acceptance_fixture.SOURCE_ID)] == [target["sync_id"]]


def test_inflight_local_tag_snapshot_survives_merge_before_publication(local_product_db, monkeypatch):
    db = local_product_db
    dataset, source, target = _setup(db, monkeypatch)
    original = db.note_graph_suggestion_store.stage_suggestions

    def merge_after_candidate_snapshot(**kwargs):
        # The generated candidate has already captured the old portable ID.
        # Interleave a real ordinary merge before the actual stage/publish path.
        assert kwargs["candidates"][0]["keyword_sync_id"] == source["sync_id"]
        _merge(db, source, target)
        return original(**kwargs)

    monkeypatch.setattr(db.note_graph_suggestion_store, "stage_suggestions", merge_after_candidate_snapshot)
    acceptance_fixture._publish(
        db,
        suggestion_id="merge-inflight",
        kind="tag",
        keyword_sync_id=source["sync_id"],
        normalized_tag="before merge",
        display_tag="Before merge",
    )
    page = db.note_graph_suggestion_store.list_suggestions(
        dataset_id=dataset,
        source_note_id=acceptance_fixture.SOURCE_ID,
        source_fingerprint=acceptance_fixture._fingerprint(db, acceptance_fixture.SOURCE_ID),
        states=("pending",),
        limit=20,
        after=None,
    )
    assert len(page.items) == 1
    assert page.items[0].display_tag == target["keyword"]
    assert page.items[0].keyword_sync_id == source["sync_id"]
    assert _accept(db, dataset, "merge-inflight").envelope["state"] == "accepted"
    assert [row["sync_id"] for row in db.get_keywords_for_note(acceptance_fixture.SOURCE_ID)] == [target["sync_id"]]


@_LOCAL_ACCEPTANCE_BACKENDS
def test_local_acceptance_keeps_survivor_after_source_restore_is_refused(local_product_db, monkeypatch):
    db = local_product_db
    dataset, source, target = _setup(db, monkeypatch)
    acceptance_fixture._publish(db, suggestion_id="merge-restore-race", kind="tag", keyword_sync_id=source["sync_id"])
    _merge(db, source, target)
    store = db.note_graph_suggestion_store
    claim = store.claim_acceptance
    refused = []

    def try_to_restore_before_publication(**kwargs):
        result = claim(**kwargs)
        assert result.envelope["state"] == "accepting"
        with pytest.raises(MergedKeywordIdentityConflict):
            db.add_keyword(source["keyword"])
        refused.append(True)
        return result

    monkeypatch.setattr(store, "claim_acceptance", try_to_restore_before_publication)
    result = _accept(db, dataset, "merge-restore-race")
    assert refused == [True]
    assert result.envelope["state"] == "accepted"
    assert [row["sync_id"] for row in db.get_keywords_for_note(acceptance_fixture.SOURCE_ID)] == [target["sync_id"]]
    assert db.get_keyword_by_id(source["id"]) is None


@_LOCAL_ACCEPTANCE_BACKENDS
@pytest.mark.parametrize("existing_tag", [False, True], ids=["new-keyword", "existing-keyword"])
def test_local_tag_acceptance_commits_and_rolls_back_keyword_membership_and_receipt(
    local_product_db, monkeypatch, existing_tag,
):
    db = local_product_db
    dataset = f"legacy:{db.client_id}"
    suggestion_id = "atomic-local-tag"
    source_id = acceptance_fixture.SOURCE_ID
    label = "Research"
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    existing = db.get_keyword_by_id(db.add_keyword(label)) if existing_tag else None
    acceptance_fixture._publish(
        db, suggestion_id=suggestion_id, kind="tag", keyword_sync_id=existing["sync_id"] if existing else None,
    )
    store = db.note_graph_suggestion_store

    def snapshot(conn):
        suggestion = store._load_suggestion(conn, dataset, suggestion_id)
        row = conn.execute(
            "SELECT * FROM note_graph_suggestion_operation_receipts "
            "WHERE owner_user_id=? AND dataset_id=? AND id=? AND operation_kind='suggestion_accept'",
            (db.client_id, dataset, suggestion.decision_receipt_id),
        ).fetchone()
        return (
            db.get_keyword_by_text(label),
            db.get_keywords_for_note(source_id),
            suggestion,
            dict(row) if row is not None else None,
        )

    original_claim = store.claim_acceptance
    original_finalize = store.finalize_acceptance_in_transaction
    claimed = []
    pending = []

    def read_committed():
        with chacha_operation(independent=True):
            return store._with_dataset_scope(dataset, snapshot)

    def interrupt_after_finalize(**kwargs):
        assert original_finalize(**kwargs).envelope["state"] == "accepted"
        pending.append(snapshot(kwargs["conn"]))
        raise RuntimeError("synthetic finalizer interruption")

    with ThreadPoolExecutor(max_workers=1) as reader:
        def committed_snapshot():
            return reader.submit(read_committed).result(timeout=15)

        def observe_claim(**kwargs):
            result = original_claim(**kwargs)
            claimed.append(committed_snapshot())
            return result

        with monkeypatch.context() as patch:
            patch.setattr(store, "claim_acceptance", observe_claim)
            patch.setattr(store, "finalize_acceptance_in_transaction", interrupt_after_finalize)
            with pytest.raises(RuntimeError, match="synthetic finalizer interruption"):
                _accept(db, dataset, suggestion_id)

        [before] = claimed
        assert before[0] == existing
        assert before[1] == []
        assert before[2].state.value == "accepting" and before[3]["state"] == "in_progress"
        assert committed_snapshot() == before

        committed = _accept(db, dataset, suggestion_id)
        assert committed.envelope["state"] == "accepted"
        saved = committed_snapshot()

    assert _accept(db, dataset, suggestion_id).envelope == committed.envelope
    [written] = pending
    for keyword, membership, suggestion, receipt in (written, saved):
        assert keyword["keyword"] == label
        assert [row["sync_id"] for row in membership] == [keyword["sync_id"]]
        expected_link = organization_link_id("notes.keyword_link", ["note", source_id, keyword["sync_id"]])
        assert suggestion.state.value == "accepted"
        assert suggestion.accepted_resource_identity == expected_link
        assert receipt["id"] == before[3]["id"]
        assert receipt["state"] == "completed" and receipt["http_status"] == 200
        if existing is not None:
            assert keyword == existing
    assert db.count_keywords() == 1


@_LOCAL_ACCEPTANCE_BACKENDS
def test_local_tag_conflict_releases_the_lease_after_product_rollback(local_product_db, monkeypatch):
    db = local_product_db
    dataset = f"legacy:{db.client_id}"
    suggestion_id = "conflicted-tag"
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    acceptance_fixture._publish(db, suggestion_id=suggestion_id, kind="tag")
    store = db.note_graph_suggestion_store
    finalize = store.finalize_acceptance_in_transaction
    staged = []

    def conflict_after_finalization(**kwargs):
        staged.append(finalize(**kwargs).envelope)
        assert db.get_keyword_by_text("Research") is not None
        assert db.get_keywords_for_note(acceptance_fixture.SOURCE_ID)
        raise ConflictError("synthetic late conflict")

    with monkeypatch.context() as patch:
        patch.setattr(store, "finalize_acceptance_in_transaction", conflict_after_finalization)
        result = _accept(db, dataset, suggestion_id)

    assert [envelope["state"] for envelope in staged] == ["accepted"]
    assert result.envelope["state"] == "pending"
    assert db.get_keyword_by_text("Research") is None
    assert db.get_keywords_for_note(acceptance_fixture.SOURCE_ID) == []
    assert _accept(db, dataset, suggestion_id).envelope == result.envelope


@_LOCAL_ACCEPTANCE_BACKENDS
def test_local_tag_acceptance_rechecks_note_after_claim(local_product_db, monkeypatch):
    db = local_product_db
    dataset = f"legacy:{db.client_id}"
    suggestion_id = "tag-on-changed-note"
    source_id = acceptance_fixture.SOURCE_ID
    fingerprint = acceptance_fixture._fingerprint(db, source_id)
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    acceptance_fixture._publish(db, suggestion_id=suggestion_id, kind="tag")
    store = db.note_graph_suggestion_store
    claim = store.claim_acceptance

    def edit_after_claim(**kwargs):
        result = claim(**kwargs)
        assert result.envelope["state"] == "accepting"
        db.update_note(source_id, {"content": "Changed before acceptance publication"}, expected_version=1)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(store, "claim_acceptance", edit_after_claim)
        with pytest.raises(RuntimeError, match="notes_graph_suggestion_conflict"):
            _accept(db, dataset, suggestion_id, source_fingerprint=fingerprint)

    replay = _accept(db, dataset, suggestion_id, source_fingerprint=fingerprint)
    assert replay.envelope["state"] == "stale"
    assert replay.envelope["error_code"] == "notes_graph_fingerprint_stale"
    assert db.get_keyword_by_text("Research") is None
    assert db.get_keywords_for_note(source_id) == []


@_LOCAL_ACCEPTANCE_BACKENDS
def test_local_tag_acceptance_acknowledges_commit_after_checkout_discard(local_product_db, monkeypatch):
    db = local_product_db
    dataset = f"legacy:{db.client_id}"
    suggestion_id = "tag-on-discarded-checkout"
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    acceptance_fixture._publish(db, suggestion_id=suggestion_id, kind="tag")
    manager = BackendManagedTransaction if db.backend_type == BackendType.POSTGRESQL else TransactionContextManager
    finish = manager._finish_publication
    discarded = []

    def discard_after_commit(transaction, *, discard=False):
        admission = transaction._publication_admission
        if admission.native_outcome == "committed":
            discarded.append(admission.connection)
            discard = True
        return finish(transaction, discard=discard)

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_finish_publication", discard_after_commit)
        result = _accept(db, dataset, suggestion_id)

    assert len(discarded) == 1
    assert result.envelope["state"] == "accepted"
    assert _accept(db, dataset, suggestion_id).envelope == result.envelope
    assert [row["keyword"] for row in db.get_keywords_for_note(acceptance_fixture.SOURCE_ID)] == ["Research"]


@pytest.mark.parametrize("local_product_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("candidate", ["existing", "merged", "new-same-label", "new-unicode-label"])
def test_sqlite_local_acceptance_preserves_prior_device_keyword_identity(local_product_db, monkeypatch, candidate):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = local_product_db
    prior = CharactersRAGDB(db.db_path, client_id="prior-device")
    try:
        source = prior.get_keyword_by_id(
            prior.add_keyword("Café STRASSE" if candidate == "new-unicode-label" else "Prior Research")
        )
        target = prior.get_keyword_by_id(prior.add_keyword("Surviving Research")) if candidate == "merged" else source
        if candidate == "merged":
            _merge(prior, source, target)
    finally:
        prior.close_all_connections()
    dataset = f"legacy:{db.client_id}"
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    acceptance_fixture._publish(
        db,
        suggestion_id="prior-device-tag",
        kind="tag",
        keyword_sync_id=None if candidate.startswith("new-") else source["sync_id"],
        normalized_tag="café strasse" if candidate == "new-unicode-label" else "prior research",
        display_tag="Cafe\u0301 Straße" if candidate == "new-unicode-label" else "Prior Research",
    )
    before = db.get_keyword_by_id(target["id"])
    result = _accept(db, dataset, "prior-device-tag")
    assert result.envelope["state"] == "accepted"
    assert [row["sync_id"] for row in db.get_keywords_for_note(acceptance_fixture.SOURCE_ID)] == [target["sync_id"]]
    assert db.get_keyword_by_id(target["id"]) == before


@pytest.mark.parametrize("local_product_db", ["sqlite"], indirect=True)
def test_sqlite_local_publication_suppresses_already_linked_prior_device_keyword(local_product_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = local_product_db
    prior = CharactersRAGDB(db.db_path, client_id="prior-device")
    try:
        keyword = prior.get_keyword_by_id(prior.add_keyword("Prior Research"))
        prior.link_note_to_keyword(acceptance_fixture.SOURCE_ID, keyword["id"])
    finally:
        prior.close_all_connections()
    dataset = f"legacy:{db.client_id}"
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    acceptance_fixture._publish(
        db,
        suggestion_id="prior-device-duplicate",
        kind="tag",
        keyword_sync_id=keyword["sync_id"],
        normalized_tag="prior research",
        display_tag="Prior Research",
    )
    page = db.note_graph_suggestion_store.list_suggestions(
        dataset_id=dataset,
        source_note_id=acceptance_fixture.SOURCE_ID,
        source_fingerprint=acceptance_fixture._fingerprint(db, acceptance_fixture.SOURCE_ID),
        states=("pending",),
        limit=20,
        after=None,
    )
    assert not page.items
    assert [row["sync_id"] for row in db.get_keywords_for_note(acceptance_fixture.SOURCE_ID)] == [keyword["sync_id"]]


@pytest.mark.parametrize("local_product_db", ["sqlite"], indirect=True)
def test_prior_device_keyword_membership_and_finalizer_roll_back_together(local_product_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = local_product_db
    prior = CharactersRAGDB(db.db_path, client_id="prior-device")
    try:
        keyword = prior.get_keyword_by_id(prior.add_keyword("Prior Research"))
    finally:
        prior.close_all_connections()
    dataset = f"legacy:{db.client_id}"
    monkeypatch.setattr(acceptance_fixture, "DATASET_ID", dataset)
    acceptance_fixture._publish(
        db,
        suggestion_id="prior-device-rollback",
        kind="tag",
        keyword_sync_id=keyword["sync_id"],
        normalized_tag="prior research",
        display_tag="Prior Research",
    )
    store = db.note_graph_suggestion_store
    original = store.finalize_acceptance_in_transaction

    def fail_after_finalization(**kwargs):
        assert original(**kwargs).envelope["state"] == "accepted"
        raise RuntimeError("synthetic finalizer interruption")

    monkeypatch.setattr(store, "finalize_acceptance_in_transaction", fail_after_finalization)
    with pytest.raises(RuntimeError, match="synthetic finalizer interruption"):
        _accept(db, dataset, "prior-device-rollback")
    assert db.get_keywords_for_note(acceptance_fixture.SOURCE_ID) == []
    assert db.get_keyword_by_id(keyword["id"]) == keyword
    assert store.get_suggestion(dataset_id=dataset, suggestion_id="prior-device-rollback").state.value == "accepting"
