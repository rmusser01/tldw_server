"""Hybrid matching and bounded direct-representative grouping on isolated readers."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderDraft, GrantRequest, Rule, ScanRequest, Scope
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import FolderSelectionRequest, ReadCommand
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Embeddings.simplified_config import EmbeddingsConfig
from tldw_Server_API.app.core.Watchlists import folder_embeddings, folder_groups, folder_rules
from tldw_Server_API.app.core.Watchlists.folder_embeddings import (
    EmbedEntry,
    EmbedRequest,
    FolderEmbeddings,
    FolderPermissions,
)
from tldw_Server_API.app.core.Watchlists.folder_groups import Entry, cluster_groups, group_entries
from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs
from tldw_Server_API.app.core.Watchlists.folder_rules import evaluate, score_topic
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.app.services import smart_folder_jobs_worker as worker
from tldw_Server_API.tests.Watchlists.test_folder_api import FOLDERS, _selection
from tldw_Server_API.tests.Watchlists.test_folder_api import clients as clients
from tldw_Server_API.tests.Watchlists.test_folder_api import db as db
from tldw_Server_API.tests.Watchlists.test_folder_grants import _approval, _claim, _transport
from tldw_Server_API.tests.Watchlists.test_folder_grants import registry as registry
from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take
from tldw_Server_API.tests.Watchlists.test_folder_rules import _group
from tldw_Server_API.tests.Watchlists.test_folder_scan import _add, _request
from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit, _rule
from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

TOPIC = {"type": "semantic", "topic": "Quantum optics", "threshold": 0.8}


def _topic(rule: dict[str, Any] = TOPIC, **kwargs: Any) -> FolderDraft:
    """Build an explicitly configured semantic rule, with no implicit provider choice."""
    return FolderDraft(name="Private name", scope=Scope(mode="all"), rule=Rule.model_validate(rule), **kwargs)


def _fixed_vectors(monkeypatch: pytest.MonkeyPatch, embed: Any) -> None:
    """Inject a single local model for grouping fixtures that supply their own exact vectors."""

    def verify(self: FolderEmbeddings, conn: Any) -> None:
        assert self.model_key == "fixture:2" and self.scan.grant_uid is None

    monkeypatch.setattr(FolderEmbeddings, "embed", embed)
    monkeypatch.setattr(FolderEmbeddings, "verify", verify)


@pytest.mark.unit
@pytest.mark.parametrize("vector", [[], [0, 0], [1], [math.nan, 1], [math.inf, 0]])
def test_invalid_cosine_is_unavailable(vector: list[float]) -> None:
    """Invalid vectors must never yield a score that negation can turn into a match."""
    with pytest.raises(ValueError):
        score_topic([1.0, 0.0], vector)


@pytest.mark.unit
@given(st.integers(-200, 200), st.integers(1, 200))
def test_cosine_scale_and_direction(x: int, y: int) -> None:
    """Magnitude does not change direction, including the negative extreme."""
    vector = [x, y]
    assert score_topic(vector, [x * 4, y * 4]) == pytest.approx(1.0)
    assert score_topic(vector, [-x, -y]) == pytest.approx(-1.0)


@pytest.mark.unit
def test_equality_unknown_and_nested_pending() -> None:
    """The first topic is irrelevant inside the conclusive OR. The second remains decisive."""
    rule = _topic(
        _group("and", _group("or", TOPIC, _rule().model_dump()), _group("not", dict(TOPIC, topic="Other")))
    ).rule
    fields = {"title": "Physics"}
    unknown = evaluate(rule, fields)
    assert unknown.truth is None and unknown.pending == ["1"]
    assert evaluate(rule, fields, {"1": math.nan}).truth is None
    assert evaluate(rule, fields, {"1": 0.79}).truth is True
    decision = evaluate(rule, fields, {"1": score_topic([1, 0], [4, 3])})
    assert decision.truth is False and not decision.pending
    reason = decision.reasons[-1]
    assert reason.score == reason.threshold == 0.8
    assert "Quantum optics" not in decision.model_dump_json()


@pytest.mark.unit
@pytest.mark.parametrize("invalid", [-1.1, 1.1, math.nan, math.inf, True, "0.8", None])
def test_validates_separate_thresholds(invalid: object) -> None:
    """A grouping threshold never substitutes for the topic threshold."""
    with pytest.raises(ValidationError):
        _topic(dict(TOPIC, threshold=invalid))
    with pytest.raises(ValidationError):
        _topic(grouping="similar", similarity_threshold=invalid)


@pytest.mark.unit
def test_bounded_direct_candidates_ignore_untrusted_ids_and_shuffle(monkeypatch: pytest.MonkeyPatch) -> None:
    """An index can over-return. Projection still limits each representative and scores only authorized IDs."""
    original = [Entry(UUID(int=index), None, 1, False) for index in range(1, 75)]
    groups = group_entries(original)
    vectors = {group.uid: [1.0, 0.0] for group in groups}
    foreign = uuid4()
    vectors[foreign] = [1.0, 0.0]
    calls = []

    @contextmanager
    def fake(allowed: dict[UUID, tuple[float, ...]]) -> Iterator[folder_groups.Search]:
        assert foreign not in allowed

        def search(uid: UUID, limit: int, remaining: set[UUID], score: folder_groups.Score) -> list[UUID]:
            calls.append((uid, limit))
            assert uid not in remaining
            assert score(uid) == score(foreign) == -math.inf
            return [foreign, *sorted(allowed, reverse=True)]

        yield search

    monkeypatch.setattr(folder_groups, "_search_index", fake)
    expected = cluster_groups(groups, vectors, 1.0)
    assert cluster_groups(groups[::-1], vectors, 1.0) == expected
    assert all(limit == 32 for _, limit in calls)
    assert len(expected[0].groups) == 32
    uids = [g.uid for g in expected[0].groups]
    assert uids == sorted(uids)
    assert sum(c.unread_articles for c in expected) == len(groups)
    vectors[groups[-1].uid] = [-1.0, 0.0]
    assert groups[-1] not in cluster_groups(groups, vectors, 1.0)[0].groups


@pytest.mark.integration
def test_decisive_or_never_calls_provider(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cheap conditions settle both previews and saved work, even when the topic is written first."""
    _add(db, _source(db, "no calls"))
    draft = _topic(_group("or", TOPIC, _rule().model_dump()))

    async def forbidden(*args: Any) -> None:
        raise AssertionError("no provider call is required")

    monkeypatch.setattr(FolderEmbeddings, "embed", forbidden)
    service = FolderService(db)
    assert service.preview(draft, None, False).sample.matched == 1
    service.save(draft, None)
    claim = _claim(db)
    assert claim.batch().matched == 1 and claim.publish()


@pytest.mark.integration
def test_remote_hybrid_preview_and_save_have_identical_proof(
    db: WatchlistsDatabase,
    registry: EmbeddingsConfig,
    clients: tuple[TestClient, TestClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the still-needed topic and approved title may leave, once per authorized run."""
    source = _source(db, "title")
    hit = _add(db, source, "Light")
    _add(db, source, "Else")
    rule = _group("and", _rule("Light").model_dump(), _group("or", TOPIC, dict(TOPIC, topic="Never send me")))
    draft = _topic(rule, grouping="similar", similarity_threshold=0.98, file_on_match=True)
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 1, "embedding": [4.0, 3.0]}]}
        )

    _transport(monkeypatch, send)
    http, _ = clients
    payload = draft.model_dump(mode="json")
    no_grant = http.post(FOLDERS + "/preview", json=payload)
    assert no_grant.status_code == 200 and no_grant.json()["sample"]["pending"] == 1
    assert not calls
    grant = _approval(db, draft, purpose="preview", future=False)
    response = http.post(FOLDERS + "/preview", params={"grant_uid": str(grant), "full": True}, json=payload)
    assert response.status_code == 202, response.text
    sample = response.json()["sample"]
    assert (sample["matched"], sample["cluster_count"], sample["unread_clusters"]) == (1, 1, 1)
    proof = next(r["reasons"] for r in sample["results"] if r["truth"])
    assert proof[-1]["score"] == proof[-1]["threshold"] == 0.8
    full = _claim(db)
    assert full.batch().complete
    service = FolderService(db)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    saved = _claim(db)
    assert saved.batch().matched == 1 and saved.publish()
    row = service.page(folder.uid, None, False, 1).groups[0]
    assert [reason.model_dump(mode="json") for reason in row.reasons] == proof
    preview = _approval(db, _edit(folder), purpose="preview", future=False)
    service.filing_preview(folder.uid, 1, grant_uid=preview)
    assert _claim(db).batch().complete
    assert calls == [{"model": "encoder", "input": ["Quantum optics", "Light"]}] * 4
    assert not db.get_item(hit.id).is_read and not db.get_item(hit.id).reviewed


@pytest.mark.integration
@pytest.mark.parametrize("operation", ["match", "similarity"])
def test_plain_draft_cannot_embed_unconfigured_operation(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """Even an otherwise valid permission cannot add an undisclosed feature."""
    item = _add(db, _source(db, "plain"))
    draft = FolderDraft(name="Plain", scope=Scope(mode="all"), rule=_rule())
    FolderService(db).save(draft, None, grant_uid=_approval(db, draft))
    claim = _claim(db)

    def forbidden(*args: Any) -> None:
        raise AssertionError("No HTTP request allowed")

    _transport(monkeypatch, forbidden)
    request = EmbedRequest.for_scan(claim.request, [EmbedEntry(UUID(item.uid), 1, 1)], operation=operation)
    with pytest.raises(FolderConflict, match="invalid_embedding_request"):
        asyncio.run(claim.embeddings().embed(request))


@pytest.mark.integration
def test_unavailable_provider_does_not_qualify_through_negation(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transport failure or no injected encoder yields pending, even under NOT."""
    _add(db, _source(db, "missing"))
    draft = _topic(_group("not", TOPIC))
    bare = FolderScanner(db).scan(ScanRequest(mode="sample", draft=draft), None, 10)
    assert bare.pending == 1 and bare.results[0].truth is None

    def fail(*args: Any) -> None:
        raise httpx.ReadTimeout("offline")

    _transport(monkeypatch, fail)
    service = FolderService(db)
    pending = service.preview(
        draft, None, False, grant_uid=_approval(db, draft, purpose="preview", future=False)
    ).sample
    assert pending.pending == 1 and pending.matched == 0 and pending.results[0].truth is None
    assert pending.reason_code == "folder_provider_unavailable"
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    claim = _claim(db)
    assert claim.batch().state == "pending"
    assert not service.summary(folder.uid).health.complete
    assert service.summary(folder.uid).health.reason_code == "folder_provider_unavailable"


@pytest.mark.integration
@pytest.mark.parametrize("outage", [True, False])
def test_worker_pending_reason_requires_provider_evidence(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, outage: bool
) -> None:
    """An empty title may stop matching without a failed request. A real outage survives later pages."""
    source = _source(db, "diagnosis")
    _add(db, source, "")
    _add(db, source, "Visible" if outage else " ")
    draft = _topic(grouping="similar", similarity_threshold=0.8)
    service = FolderService(db)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ReadTimeout("private provider details")

    _transport(monkeypatch, send)
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda owner: db))
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", staticmethod(lambda owner: CollectionsDatabase.from_backend(owner, db.backend))
    )
    jobs = FolderJobs(db)
    job = _take(jobs.manager, "diagnostic")
    if outage:
        with pytest.raises(worker.ScanError, match="folder_provider_unavailable"):
            asyncio.run(worker.handle_folder_job(job))
    else:
        result = asyncio.run(worker.handle_folder_job(job))
        assert result["state"] == "completed"
    health = service.summary(folder.uid).health
    assert health.retryable is outage
    assert health.reason_code == ("folder_provider_unavailable" if outage else None)
    assert bool(calls) is outage
    assert not FolderScanner(db).members(folder.uid)


@pytest.mark.integration
def test_comparison_timeout_in_similar_folder_is_not_a_provider_failure(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing deterministic answer cannot establish that a provider is unavailable."""
    _add(db, _source(db, "timeout"), "Physics")

    def timeout(*args: Any) -> None:
        raise TimeoutError

    monkeypatch.setattr(folder_rules, "_match", timeout)
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic"))
    draft = _topic(_rule().model_dump(), grouping="similar", similarity_threshold=0.8)
    service = FolderService(db)
    folder = service.save(draft, None)
    page = _claim(db).batch()
    assert page.pending == 1 and page.results[0].pending == ["timeout"]
    assert service.summary(folder.uid).health.reason_code == "evaluation_pending"


@pytest.mark.integration
def test_failed_provider_on_an_earlier_page_keeps_its_reason(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A final page containing only an empty title cannot erase the known cause on page one."""
    source = _source(db, "multi-page")
    _add(db, source, "")
    _add(db, source, "Visible")
    draft = _topic()
    service = FolderService(db)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))

    async def send(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private provider details")

    _transport(monkeypatch, send)
    claim = _claim(db)
    first = claim.batch(limit=1)
    assert first.state == "scanning" and first.pending == 1
    last = claim.batch(limit=1)
    assert last.state == "pending" and last.pending == 1
    assert last.results[0].truth is None and last.results[0].reasons[0].issue == "missing"
    assert not last.results[0].pending
    assert service.summary(folder.uid).health.reason_code == "folder_provider_unavailable"


@pytest.mark.integration
def test_missing_group_vectors_leave_exact_articles_and_incomplete_health(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither a silent fallback nor a failed grouping may conceal readable exact results."""
    _add(db, _source(db, "physics"))
    service = FolderService(db)
    draft = FolderDraft(
        name="Near", rule=_rule(), scope=Scope(mode="all"), grouping="similar", similarity_threshold=0.9
    )

    def forbidden(*args: Any) -> None:
        raise AssertionError("Remote configuration alone is not approval")

    _transport(monkeypatch, forbidden)
    sample = service.preview(draft, None, False).sample
    assert sample.grouping_incomplete and sample.matched == 1
    folder = service.save(draft, None)
    claim = _claim(db)
    assert claim.batch().matched == 1 and claim.publish()
    page = service.page(folder.uid, None, False, 1)
    assert page.unread == 1 and page.groups[0].unread
    assert page.grouping_incomplete and not page.health.complete
    assert page.health.reason_code == "grouping_incomplete"
    preview = FolderScanner(db).scan(_request(folder, "preview"), None, 10)
    assert not preview.complete and preview.state == "pending"


@pytest.mark.integration
def test_similarity_is_not_read_equivalence(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """B resembles C, but a direct match to A is mandatory. Reading A leaves B untouched."""
    feed = _source(db, "coverage")
    c, b, a = [UUID(_add(db, feed, title).uid) for title in ("Physics C", "Physics B", "Physics A")]
    vectors = {a: [1.0, 0.0], b: [0.8, 0.6], c: [0.28, 0.96]}
    calls = []

    async def embed(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        assert request.operation == "similarity" and not request.topics
        calls.append(request)
        self.model_key = "fixture:2"
        return [vectors[entry.uid] for entry in request.entries]

    _fixed_vectors(monkeypatch, embed)
    service = FolderService(db)
    draft = FolderDraft(
        name="Coverage", scope=Scope(mode="all"), rule=_rule("Physics"), grouping="similar", similarity_threshold=0.8
    )
    uid = service.save(draft, None).uid
    claim = _claim(db)
    assert claim.job["job_type"] == "semantic"
    assert claim.batch().state == "ready"
    assert claim.publish()
    sent = len(calls)
    page = service.page(uid, None, False, 10)
    cluster_ids = [[group.representative.uid for group in cluster.groups] for cluster in page.clusters]
    assert cluster_ids == [[a, b], [c]]
    assert (page.unread, page.unread_articles) == (2, 3)
    group = page.clusters[0].representative
    request = _selection(uid, selection="group", group_uid=group.uid, group_version=group.version)
    sync = ReadingSync(db, CollectionsDatabase.from_backend(db.user_id, db.backend))
    frozen = sync.freeze_folder(FolderSelectionRequest.model_validate(request))
    assert frozen.target_uids == (a,)
    sync.apply(ReadCommand(folder_uid=uid, operation_id=uuid4(), selection_id=frozen.selection_id, action="read"))
    refreshed = service.page(uid, None, False, 1)
    assert refreshed.clusters[0].groups[1].representative.is_read is False
    assert refreshed.clusters[0].unread_articles == 1
    assert (refreshed.unread, refreshed.unread_articles) == (2, 2)
    assert service.page(uid, refreshed.next_cursor, False, 1).clusters[0].representative.representative.uid == c
    assert len(calls) == sent


@pytest.mark.integration
def test_removal_incremental_rebuild_and_edit_agree(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost representative breaks the display immediately. Recompute surviving neighbors on publication."""
    source = _source(db, "changed")
    c, b, a = [_add(db, source, title) for title in ("PhysicsC", "PhysicsB", "PhysicsA")]
    vectors = {UUID(a.uid): [1.0, 0.0], UUID(b.uid): [0.8, 0.6], UUID(c.uid): [0.28, 0.96]}
    calls = []

    async def embed(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        self.model_key = "fixture:2"
        calls.extend(ref.uid for ref in request.entries)
        return [vectors[ref.uid] for ref in request.entries]

    _fixed_vectors(monkeypatch, embed)
    service = FolderService(db)
    draft = FolderDraft(
        name="Topic", rule=_rule(), scope=Scope(mode="all"), grouping="similar", similarity_threshold=0.79
    )
    folder = service.save(draft, None)

    def publish(request: ScanRequest) -> list[list[UUID]]:
        scanner = FolderScanner(db, embeddings=FolderEmbeddings(db, request))
        progress = scanner.scan(request, None, 1)
        while progress.next_cursor:
            progress = scanner.scan(request, progress.next_cursor, 1)
        assert scanner.publish(request.scan_uid)
        page = service.page(folder.uid, None, False, 10)
        return [[g.representative.uid for g in cluster.groups] for cluster in page.clusters]

    for item in (b, c, a):
        incremental = publish(_request(folder, "incremental", item))
    assert incremental == [[UUID(a.uid), UUID(b.uid)], [UUID(c.uid)]]
    assert incremental == publish(_request(folder, "rebuild"))
    db.update_item_flags(a.id, status="ignored")
    stale = service.page(folder.uid, None, False, 10)
    assert stale.grouping_incomplete and stale.unread == 2
    calls.clear()
    current = publish(_request(folder, "incremental", a))
    assert current == [[UUID(b.uid), UUID(c.uid)]] and not calls
    assert current == publish(_request(folder, "rebuild"))
    edited = service.save(_edit(folder, similarity_threshold=0.99), folder.revision)
    assert publish(_request(edited, "rebuild")) == [[UUID(b.uid)], [UUID(c.uid)]]


@pytest.mark.integration
def test_semantic_catch_up_and_late_text_preserve_filing_boundary(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a still-original new match may file. A catch-up runs the same evaluator as the first page."""
    feed = _source(db, "automatic")
    historical = _add(db, feed, "old")
    service = FolderService(db)
    folder = service.save(_topic(file_on_match=True), None)
    claim = _claim(db)
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    calls = []

    async def embed(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        self.model_key = "fixture:2"
        assert request.topics == (0,) and request.operation == "match"
        calls.extend(ref.uid for ref in request.entries)
        return [[1.0, 0.0]] * (len(request.entries) + 1)

    _fixed_vectors(monkeypatch, embed)
    assert claim.batch(collections).state == "ready"
    original = _add(db, feed, "new")
    late = _add(db, feed, "")
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(late.uid, {"title": "new text"})
    assert claim.publish(collections)
    assert set(calls) == {UUID(item.uid) for item in [historical, original, late]}
    assert [db.get_item(item.id).is_read for item in [historical, original, late]] == [False, True, False]
    assert not any(db.get_item(item.id).reviewed for item in [historical, original, late])
    assert len(service.page(folder.uid, None, False, 10).groups) == 3


@pytest.mark.integration
def test_batch_limit_and_revoke_between_actual_calls(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full provider payload contains the topic plus at most 31 titles. Revocation blocks the next payload."""
    from tldw_Server_API.app.core.Watchlists.folder_embeddings import FolderPermissions

    feed = _source(db, "batch")
    for index in range(32):
        _add(db, feed, f"Title{index}")
    draft = _topic()
    uid = _approval(db, draft)
    folder = FolderService(db).save(draft, None, grant_uid=uid)
    claim = _claim(db)
    sent = []

    async def send(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        sent.append(texts)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(texts)]})

    _transport(monkeypatch, send)
    original = FolderEmbeddings.embed

    async def revoke(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        result = await original(self, request)
        FolderPermissions(db).revoke(uid)
        return result

    monkeypatch.setattr(FolderEmbeddings, "embed", revoke)
    with pytest.raises(FolderConflict, match="folder_permission_required"):
        claim.batch()
    assert len(sent) == 1 and len(sent[0]) == 32 and sent[0][0] == TOPIC["topic"]
    assert not FolderService(db).page(folder.uid, None, False, 10).groups


@pytest.mark.integration
@pytest.mark.parametrize("change", ["local_model", "index_unavailable"])
def test_local_identity_and_index_failures(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A replacement model cannot publish stale scores. A failed grouping index preserves exact matches."""
    from pathlib import Path

    from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderProvider

    source = _source(db, "local_model")
    for title in ("First", "Second"):
        _add(db, source, title)
    local = FolderProvider(id="offline", provider="huggingface", model="tiny", endpoint=None, local=True)

    def providers(owner: str) -> list[folder_embeddings._Target]:
        return [folder_embeddings._Target(local, None, Path("test-model"), owner)]

    def encode(owner: str, directory: Path, revision: str, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(folder_embeddings, "_providers", providers)
    monkeypatch.setattr(folder_embeddings, "_encode", encode)
    service = FolderService(db)
    folder = service.save(_topic(grouping="similar", similarity_threshold=0.9), None)
    claim = _claim(db)
    assert claim.batch().matched == 2
    if change == "local_model":
        local = local.model_copy(update={"id": "changed"})
        assert not claim.publish()
        assert service.get(folder.uid).active_revision is None
    else:

        def unavailable(*args: Any) -> None:
            raise RuntimeError("local index unavailable")

        monkeypatch.setattr(folder_groups, "_search_index", unavailable)
        assert claim.publish()
        page = service.page(folder.uid, None, False, 10)
        assert page.grouping_incomplete and page.unread == page.unread_articles == 2


@pytest.mark.integration
def test_remote_scans_keep_prior_clusters_until_rebuild(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote alias cannot prove immutable model identity across separate Jobs."""
    feed = _source(db, "remote")
    _add(db, feed, "PhysicsA")
    _add(db, feed, "PhysicsB")
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        calls.append(inputs)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(inputs)]})

    _transport(monkeypatch, send)
    service = FolderService(db)
    draft = FolderDraft(
        name="Near", rule=_rule(), scope=Scope(mode="all"), grouping="similar", similarity_threshold=0.8
    )
    grant = _approval(db, draft)
    folder = service.save(draft, None, grant_uid=grant)
    first = _claim(db)
    assert first.batch().matched == 2 and first.publish()
    page = service.page(folder.uid, None, False, 10)
    assert page.unread == 1 and not page.grouping_incomplete
    item = _add(db, feed, "PhysicsC")
    first.jobs.enqueue(_request(folder, "incremental", item).model_copy(update={"grant_uid": grant}))
    incremental = _claim(db)
    assert incremental.batch().matched == 1 and incremental.publish()
    later = service.page(folder.uid, None, False, 10)
    assert later.grouping_incomplete and [c.unread_articles for c in later.clusters] == [1, 2]
    assert later.clusters[1].uid == page.clusters[0].uid
    service.rebuild(folder.uid)
    rebuild = _claim(db)
    assert rebuild.batch().matched == 3 and rebuild.publish()
    final = service.page(folder.uid, None, False, 10)
    assert not final.grouping_incomplete and final.unread == 1 and final.unread_articles == 3
    assert len(calls) == 3 and calls[1] == ["PhysicsC"]


@pytest.mark.integration
def test_rescored_remote_representative_cannot_reclaim_old_members(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing A's content preserves its entry ID but retires B's previous proof of similarity."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import GrantRequest
    from tldw_Server_API.app.core.Watchlists.folder_embeddings import FolderPermissions

    source = _source(db, "rescored")
    b = _add(db, source, "PhysicsB")
    a = _add(db, source, "PhysicsA")

    async def send(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        vectors = [[0.0, 1.0] if "replacement" in text else [1.0, 0.0] for text in texts]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]})

    _transport(monkeypatch, send)
    draft = FolderDraft(
        name="Near", rule=_rule(), scope=Scope(mode="all"), grouping="similar", similarity_threshold=0.8
    )
    permissions = FolderPermissions(db)
    grant = permissions.issue(
        GrantRequest(
            provider_id=permissions.providers()[0].id,
            draft=draft,
            fields=["title", "summary"],
            approved=True,
            purpose="ongoing",
            allow_future=True,
        )
    )
    service = FolderService(db)
    folder = service.save(draft, None, grant_uid=grant.uid)
    claim = _claim(db)
    assert claim.batch().matched == 2 and claim.publish()
    assert service.summary(folder.uid).unread == 1
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(a.uid, {"summary": "replacement"})
    claim.jobs.enqueue(_request(folder, "incremental", a).model_copy(update={"grant_uid": grant.uid}))
    update = _claim(db)
    assert update.batch().matched == 1 and update.publish()
    page = service.page(folder.uid, None, False, 10)
    assert page.grouping_incomplete and page.unread == page.unread_articles == 2
    assert [[g.representative.uid for g in c.groups] for c in page.clusters] == [[UUID(a.uid)], [UUID(b.uid)]]


@pytest.mark.integration
@pytest.mark.parametrize("fields", [("title",), ("title", "summary")])
def test_renewal_preserves_filing_boundary_only_for_unchanged_inputs(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, fields: tuple[str, ...]
) -> None:
    """A rename with the original approval keeps its eligibility. Expanding the text resets it."""
    permissions = FolderPermissions(db)
    service = FolderService(db)
    draft = _topic(file_on_match=True)
    prior = service.save(draft, None, grant_uid=_approval(db, draft))
    edit = _edit(prior, name="New label")
    (choice,) = permissions.providers()
    grant = permissions.issue(
        GrantRequest(
            draft=edit,
            expected_revision=prior.revision,
            purpose="ongoing",
            approved=True,
            provider_id=choice.id,
            fields=fields,
            allow_future=True,
        )
    )
    updated = service.save(edit, prior.revision, grant_uid=grant.uid)
    assert (updated.rule_revision == prior.rule_revision) is (fields == ("title",))
    assert (updated.filing_from_seq == prior.filing_from_seq) is (fields == ("title",))


@pytest.mark.integration
def test_pending_delivery_history_blocks_folder_work(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An intermediate migration checkpoint cannot authorize work or consume grants."""
    _add(db, _source(db, "migrating"))
    service = FolderService(db)
    draft = _topic()
    service.save(draft, None, grant_uid=_approval(db, draft))
    claim = _claim(db)
    _transport(monkeypatch, lambda request: pytest.fail("unexpected provider traffic during migration"))
    db.backend.execute("INSERT INTO reader_delivery_migration(user_id,complete) VALUES (?,0)", (db.user_id,))
    assert not service.capabilities().reader_ready
    with pytest.raises(FolderConflict, match="reader_not_ready"):
        service.save(draft, None)
    with pytest.raises(FolderConflict, match="reader_not_ready"):
        _approval(db, draft)
    with pytest.raises(FolderConflict, match="reader_not_ready"):
        claim.batch()
    db.backend.execute("UPDATE reader_delivery_migration SET complete=1 WHERE user_id=?", (db.user_id,))
    assert service.capabilities().reader_ready


@pytest.mark.integration
def test_changed_scoring_model_cannot_file_previous_miss(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A renewed scoring model may add older results, but only new matches may file."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed

    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    delivery = DeliveryService(db, collections)
    assert delivery.migrate()
    feed = UUID(_feed(db, "science").uid)
    service = FolderService(db, collections)
    draft = _topic(file_on_match=True)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))

    async def send(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [1.0, 0.0] if not i or inputs["model"] == "new" else [0.0, 1.0]}
                    for i in range(len(inputs["input"]))
                ]
            },
        )

    _transport(monkeypatch, send)
    assert delivery.register(feed, ARTICLE, monitor_uid=None)
    first = _claim(db)
    assert first.batch(collections).matched == 0 and first.publish(collections)
    registry.providers[0].models = ["new"]
    edit = _edit(folder)
    service.save(edit, folder.revision, grant_uid=_approval(db, edit))
    replacement = _claim(db)
    assert replacement.batch(collections).matched == 1 and replacement.publish(collections)
    assert not db.get_item(1).is_read and not collections.get_content_item(1).is_read
    assert delivery.register(feed, dict(ARTICLE, guid="new", url="https://example.org/new"), monitor_uid=None)
    fresh = _claim(db)
    assert fresh.batch(collections).matched == 1 and fresh.publish(collections)
    assert db.get_item(2).is_read


@pytest.mark.integration
def test_projection_change_keeps_staged_inference(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproject linked reads without resending unchanged titles or losing similarity evidence."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.core.Watchlists.reader_state import SelectionIntent
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed

    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    delivery = DeliveryService(db, collections)
    assert delivery.migrate()
    feed = UUID(_feed(db, "projection").uid)
    for i in range(3):
        assert delivery.register(feed, dict(ARTICLE, guid=str(i), url=f"https://example.org/{i}"), monitor_uid=None)
    draft = _topic(grouping="similar", similarity_threshold=0.8)
    service = FolderService(db, collections)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        calls.append(inputs)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(inputs)]})

    _transport(monkeypatch, send)
    claim = _claim(db)
    assert claim.batch(collections, limit=2).next_cursor
    assert claim.batch(collections, limit=2).state == "ready"
    sync = ReadingSync(db, collections)
    intent = SelectionIntent(action="read", origin="collections")
    sync.apply_linked(sync.freeze(intent, [UUID(collections.get_content_item(1).uid)]), True, uuid4())
    while not claim.publish(collections):
        assert claim.page.state == "catching_up" and len(calls) <= 2
    assert len(calls) == 2
    result = service.page(folder.uid, None, False, 10)
    assert result.unread == 1 and result.unread_articles == 2 and not result.grouping_incomplete


@pytest.mark.integration
@pytest.mark.parametrize("semantic", [True, False])
def test_blank_approved_text_does_not_block_other_entries(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, semantic: bool
) -> None:
    """With title-only permission an untitled article cannot block match or similarity for other titles."""
    source = _source(db, "untitled")
    _add(db, source, "PhysicsB")
    blank = _add(db, source, "")
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(blank.uid, {"summary": "not approved"})
    _add(db, source, "PhysicsA")
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        calls.append(inputs)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(inputs)]})

    _transport(monkeypatch, send)
    rule = TOPIC if semantic else {"type": "predicate", "field": "url", "operator": "prefix", "value": "https://"}
    draft = _topic(rule, grouping="similar", similarity_threshold=0.8)
    grant = _approval(db, draft, purpose="preview", future=False)
    sample = FolderService(db).preview(draft, None, False, grant_uid=grant).sample
    assert calls == [([TOPIC["topic"]] if semantic else []) + ["PhysicsA", "PhysicsB"]]
    assert (sample.matched, sample.pending, sample.cluster_count) == ((2, 1, 1) if semantic else (3, 0, 2))
    assert sample.grouping_incomplete is (not semantic)
    if semantic:
        assert sample.results[1].truth is None and sample.results[1].pending == ["0"]
        service = FolderService(db)
        folder = service.save(draft, None, grant_uid=_approval(db, draft))
        first = _claim(db)
        assert first.batch().state == "ready" and first.publish()
        assert len(FolderScanner(db).members(folder.uid)) == 2
        with db.transaction() as conn:
            DeliveryRepository(db, conn).enrich(blank.uid, {"title": "PhysicsC"})
        first.jobs.enqueue(
            _request(folder, "incremental", blank).model_copy(update={"grant_uid": first.request.grant_uid})
        )
        update = _claim(db)
        assert update.batch().state == "ready" and update.publish()
        assert len(FolderScanner(db).members(folder.uid)) == 3
        assert all("not approved" not in body for body in calls)


@pytest.mark.integration
def test_similarity_search_runs_outside_preview_and_publication_locks(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final preview, a late arrival and incremental publication all need an unlocked index."""
    source = _source(db, "unlocked")
    _add(db, source, "PhysicsA")
    _add(db, source, "PhysicsB")
    searches = []
    embedded = []
    original = folder_groups._search_index

    @contextmanager
    def observe(vectors: Any) -> Iterator[Any]:
        searches.append((len(vectors), getattr(db._local, "backend_pin", None) is not None))
        with original(vectors) as search:
            yield search

    async def embed(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        embedded.append(len(request.entries))
        self.model_key = "fixture:2"
        return [[1.0, 0.0] for _ in request.entries]

    monkeypatch.setattr(folder_groups, "_search_index", observe)
    _fixed_vectors(monkeypatch, embed)
    draft = FolderDraft(
        name="Near", rule=_rule(), scope=Scope(mode="all"), grouping="similar", similarity_threshold=0.8
    )
    service = FolderService(db)
    assert service.preview(draft, None, False).sample.cluster_count == 1
    folder = service.save(draft, None)
    first = _claim(db)
    assert first.batch().matched == 2
    _add(db, source, "PhysicsC")
    assert first.publish()
    last = _add(db, source, "PhysicsD")
    first.jobs.enqueue(_request(folder, "incremental", last))
    incremental = _claim(db)
    assert incremental.batch().matched == 1 and incremental.publish()
    assert searches == [(2, False), (3, False), (4, False)]
    assert embedded == [2, 2, 1, 1]


@pytest.mark.integration
def test_incremental_publication_totals_count_all_live_groups(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Progress and deltas describe a single insertion. Both kinds of group counts cover the whole folder."""
    source = _source(db, "increment")
    a = _add(db, source, "PhysicsA")
    b = _add(db, source, "PhysicsB")
    db.update_item_flags(a.id, is_read=True)
    directions = {UUID(a.uid): [1.0, 0.0], UUID(b.uid): [0.0, 1.0]}

    async def embed(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        self.model_key = "fixture:2"
        return [directions[ref.uid] for ref in request.entries]

    _fixed_vectors(monkeypatch, embed)
    draft = FolderDraft(
        name="Near", rule=_rule(), scope=Scope(mode="all"), grouping="similar", similarity_threshold=0.8
    )
    service = FolderService(db)
    folder = service.save(draft, None)
    first = _claim(db)
    assert first.batch().matched == 2 and first.publish()
    c = _add(db, source, "PhysicsC")
    directions[UUID(c.uid)] = [-1.0, 0.0]
    first.jobs.enqueue(_request(folder, "incremental", c))
    incremental = _claim(db)
    assert incremental.batch().state == "ready"
    published = incremental.batch()
    assert published.state == "published"
    assert (published.processed, published.matched, published.added, published.removed) == (1, 1, 1, 0)
    assert (published.group_count, published.unread_groups) == (3, 2)
    assert (published.cluster_count, published.unread_clusters) == (3, 2)


@pytest.mark.unit
@pytest.mark.parametrize("direction", [1, -1])
def test_exact_cosine_endpoints(direction: int) -> None:
    """Do not move a parallel or antiparallel vector off an inclusive endpoint through round-off."""
    score = score_topic([1.0, 1.0], [direction, direction])
    assert score == direction
    assert evaluate(_topic(dict(TOPIC, threshold=1.0)).rule, {}, {"0": score}).truth is (direction == 1)
    assert score_topic([1.0, 1.0], [1.0, 1.000001]) < 1


@pytest.mark.integration
@pytest.mark.parametrize("same", [True, False])
def test_real_index_ties_are_stable_across_rebuilds(same: bool) -> None:
    """Exercise the real search index at the 32-candidate boundary with tied but shuffled inputs."""
    count = 139 if same else 68
    groups = group_entries([Entry(UUID(int=i + 1), None, 1, False) for i in range(count)])
    if same:
        vectors = {g.uid: [1.0, 1.0] for g in groups}
    else:
        vectors = {g.uid: [4.0] + [3.0 if i == j else 0.0 for j in range(1, count)] for i, g in enumerate(groups)}
    results = []
    for ordered in (groups, groups[::-1], groups[::2] + groups[1::2]):
        clusters = cluster_groups(ordered, {g.uid: vectors[g.uid] for g in ordered}, 1.0 if same else 0.8)
        results.append([[g.uid for g in c.groups] for c in clusters])
    assert results[0] == results[1] == results[2]
    assert results[0][0] == [g.uid for g in groups[:33]]
    assert all(len(group) <= 33 for group in results[0])
    if same:
        assert [len(group) for group in results[0]] == [33, 33, 33, 33, 7]


@pytest.mark.integration
def test_mixed_direction_ties_share_one_uid_cutoff() -> None:
    """Tied directions must share the shortlist even when one alone can fill it."""
    ids = [UUID(int=i) for i in range(1, 35)]
    groups = group_entries([Entry(uid, None, 1, False) for uid in ids])
    vectors = {uid: [4.0, 3.0] for uid in ids}
    vectors[ids[0]] = [1.0, 0.0]
    vectors[ids[2]] = [4.0, -3.0]
    clusters = cluster_groups(groups, vectors, 0.8)
    assert [[group.uid for group in cluster.groups] for cluster in clusters] == [ids[:33], ids[33:]]


@pytest.mark.integration
def test_nearest_hit_can_precede_the_representative() -> None:
    """The query UID has a rank offset larger than the distance to the older neighbor."""
    older, newer = UUID(int=1), UUID(int=2)
    groups = group_entries([Entry(older, None, 1, False), Entry(newer, None, 2, False)])
    clusters = cluster_groups(groups, {newer: [1.0, 0.0], older: [1.0, 1e-7]}, 0.9)
    assert [[group.uid for group in cluster.groups] for cluster in clusters] == [[newer, older]]


@pytest.mark.integration
def test_orthogonal_ties_use_cosine_before_the_uid_cutoff() -> None:
    """Axis and diagonal are both orthogonal, even if their rounded Euclidean distances differ."""
    ids = [UUID(int=i) for i in range(1, 35)]
    groups = group_entries([Entry(uid, None, 1, False) for uid in ids])
    vectors = {uid: [0.0, 1.0, 1.0] for uid in ids}
    vectors[ids[0]] = [1.0, 0.0, 0.0]
    vectors[ids[1]] = [0.0, 1.0, 0.0]
    clusters = cluster_groups(groups, vectors, 0.0)
    assert [[group.uid for group in cluster.groups] for cluster in clusters] == [ids[:33], ids[33:]]
