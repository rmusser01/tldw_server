"""Exercise Smart Folder consent on real owner, Jobs, HTTP and offline model boundaries."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderDraft, GrantRequest, ScanRequest, Scope
from tldw_Server_API.app.core.DB_Management import folder_grants
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Embeddings import simplified_config
from tldw_Server_API.app.core.Embeddings.simplified_config import EmbeddingsConfig, ProviderConfig
from tldw_Server_API.app.core.http_client import create_async_client
from tldw_Server_API.app.core.Watchlists import folder_access, folder_embeddings
from tldw_Server_API.app.core.Watchlists.folder_embeddings import (
    EmbedEntry,
    EmbedRequest,
    FolderEmbeddings,
    FolderPermissions,
)
from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs, ScanClaim
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.tests.Watchlists.test_folder_api import FOLDERS, USERS
from tldw_Server_API.tests.Watchlists.test_folder_api import clients as clients
from tldw_Server_API.tests.Watchlists.test_folder_api import db as db
from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take
from tldw_Server_API.tests.Watchlists.test_folder_scan import _add
from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft as _plain
from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

pytestmark = pytest.mark.integration
ENDPOINT = "https://approved.example/v1/embeddings"
ProviderCalls = list[httpx.Request]


def _draft(scope: Scope) -> FolderDraft:
    """Authorize similarity only, so article-only probes exercise a real configured operation."""
    return _plain(scope).model_copy(update={"grouping": "similar", "similarity_threshold": 0.8})


def _transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    """Exercise the production client factory and request hooks with an in-memory transport."""

    def client(**kwargs: Any) -> httpx.AsyncClient:
        return create_async_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(folder_embeddings, "create_async_client", client)


@pytest.fixture()
def registry(monkeypatch: pytest.MonkeyPatch) -> EmbeddingsConfig:
    """Make a misleading local alias point at an off-host OpenAI-compatible server."""
    config = EmbeddingsConfig(
        providers=[
            ProviderConfig(
                name="local", api_url=ENDPOINT, models=["encoder"], api_key="fixture", fallback_provider="openai"
            )
        ],
        default_provider="local",
        default_model="encoder",
    )
    monkeypatch.setattr(simplified_config, "get_config", lambda: config)
    monkeypatch.setattr(folder_embeddings, "settings", {})

    async def active(owner: int) -> bool:
        return owner in {124, 125}

    monkeypatch.setattr(folder_access, "active_owner", active)
    return config


def test_revoke_between_batches_prevents_next_dispatch(
    db: WatchlistsDatabase,
    clients: tuple[TestClient, TestClient],
    registry: EmbeddingsConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second batch must consult current consent even on the same valid Jobs lease."""
    http, other = clients
    source = _source(db, "provider")
    articles = [_add(db, source, text) for text in ("Private one", "Private two")]
    draft = _draft(Scope(mode="all")).model_dump(mode="json")
    choices = http.get(FOLDERS + "/providers")
    assert choices.status_code == 200
    (choice,) = choices.json()
    assert choice["endpoint"] == ENDPOINT and not choice["local"]
    assert "fixture" not in choices.text
    grant = http.post(
        FOLDERS + "/grants",
        json={
            "purpose": "ongoing",
            "provider_id": choice["id"],
            "approved": True,
            "draft": draft,
            "fields": ["title"],
            "allow_future": True,
        },
    )
    assert grant.status_code == 201
    uid = grant.json()["uid"]
    assert other.delete(FOLDERS + "/grants/" + uid).status_code == 404
    created = http.post(FOLDERS, params={"grant_uid": uid}, json=draft)
    assert created.status_code == 201
    saved = created.json()
    assert saved["grant_uid"] == uid
    assert saved["grant"] == {**grant.json(), "folder_uid": saved["uid"], "expires_at": None}
    assert http.get(FOLDERS + "/" + saved["uid"]).json()["grant"] == saved["grant"]
    jobs = FolderJobs(db)
    job = _take(jobs.manager, "consent")
    assert job["job_type"] == "semantic"
    assert set(job["payload"]) == {"scan_uid"}
    claim = jobs.claim(job)
    destinations: list[str] = []
    fallback_calls: list[str] = []

    async def send(request: httpx.Request) -> httpx.Response:
        """Spy at the actual outbound transport with no socket or model download."""
        endpoint = str(request.url)
        (destinations if endpoint == ENDPOINT else fallback_calls).append(endpoint)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 1.0]}]})

    _transport(monkeypatch, send)

    def batch(index: int) -> list[list[float]]:
        """A server-issued reference contains neither text nor client-selected targets."""
        request = EmbedRequest.for_scan(
            claim.request, [EmbedEntry(UUID(articles[index].uid), 1, 1)], operation="similarity"
        )
        return asyncio.run(claim.embeddings().embed(request))

    assert batch(0) == [[0.5, 1.0]]
    assert http.delete(FOLDERS + "/grants/" + uid).status_code == 204
    assert http.get(FOLDERS + "/" + saved["uid"]).json()["grant"] is None
    with pytest.raises(FolderConflict):
        batch(1)
    assert destinations == [ENDPOINT]
    assert fallback_calls == []


@pytest.fixture(autouse=True)
def provider_calls(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    """No test may send provider traffic, including the offline failure case."""
    seen: ProviderCalls = []

    async def send(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 1.0]}]})

    _transport(monkeypatch, send)
    return seen


def _approval(db: WatchlistsDatabase, draft: FolderDraft, *, purpose: str = "ongoing", future: bool = True) -> UUID:
    """Use a real server choice with explicit approval of just titles."""
    permissions = FolderPermissions(db)
    (choice,) = permissions.providers()
    request = GrantRequest(
        draft=draft,
        purpose=purpose,
        approved=True,
        provider_id=choice.id,
        fields=["title"],
        allow_future=future,
        expected_revision=1 if draft.uid else None,
    )
    return permissions.issue(request).uid


def _claim(db: WatchlistsDatabase) -> ScanClaim:
    """Acquire the next committed request from the isolated Jobs store."""
    jobs = FolderJobs(db)
    return jobs.claim(_take(jobs.manager, "reader"))


def _embed(claim: ScanClaim, uid: UUID, period: int = 1, version: int = 1) -> list[list[float]]:
    """Exercise the real worker boundary used for similarity and topic batches."""
    request = EmbedRequest.for_scan(claim.request, [EmbedEntry(uid, period, version)], operation="similarity")
    return asyncio.run(claim.embeddings().embed(request))


@pytest.fixture()
def approved(db: WatchlistsDatabase, registry: EmbeddingsConfig) -> tuple[ScanClaim, UUID]:
    """Create an approved job with one live entry."""
    item = _add(db, _source(db, "news"), "private item")
    draft = _draft(Scope(mode="all"))
    FolderService(db).save(draft, None, grant_uid=_approval(db, draft))
    return _claim(db), UUID(item.uid)


def test_default_remote_unreachable_for_sample_creation_retry_and_similarity(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, provider_calls: ProviderCalls
) -> None:
    """A model default or local label cannot serve as permission, including on retry."""
    item = UUID(_add(db, _source(db, "alias")).uid)
    service = FolderService(db)
    draft = _draft(Scope(mode="all"))
    sample = ScanRequest(mode="sample", draft=draft)
    request = EmbedRequest.for_scan(sample, [EmbedEntry(item, 0, 1)], operation="similarity")
    with pytest.raises(FolderConflict):
        asyncio.run(FolderEmbeddings(db, sample).embed(request))
    service.preview(draft, item, False)
    service.save(draft, None)
    first = _claim(db)
    with pytest.raises(FolderConflict):
        _embed(first, item)
    first.fail("folder_permission_required")
    first.jobs.retry(first.request.scan_uid)
    with pytest.raises(FolderConflict):
        _embed(_claim(db), item)
    assert not provider_calls


@pytest.mark.parametrize(
    "change",
    [
        "endpoint",
        "model",
        "provider",
        "disabled",
        "policy",
        "rollout",
        "lease",
        "pause",
        "version",
        "period",
        "entry",
        "revision",
    ],
)
def test_stale_attempts_send_no_text(
    approved: tuple[ScanClaim, UUID],
    registry: EmbeddingsConfig,
    provider_calls: ProviderCalls,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Late configuration, authorization and candidate changes invalidate the original attempt."""
    claim, entry = approved
    (item,) = registry.providers
    service = FolderService(claim.jobs.db)
    if change == "endpoint":
        item.api_url = "https://another.example/v1/embeddings"
    elif change == "model":
        item.models = ["other-model"]
    elif change == "provider":
        item.name = "openai"
    elif change == "disabled":
        item.enabled = False
    elif change == "policy":
        monkeypatch.setitem(folder_embeddings.settings, "ALLOWED_EMBEDDING_MODELS", ["different"])
    elif change == "rollout":
        monkeypatch.setenv(USERS, "")
    elif change == "lease":
        claim.lost.set()
    elif change == "pause":
        service.pause(claim.request.folder_uid, "processing", 1)
    elif change == "revision":
        draft = _plain(Scope(mode="all")).model_copy(update={"uid": claim.request.folder_uid, "grouping": "separate"})
        service.save(draft, 1)
    with pytest.raises(FolderConflict):
        _embed(
            claim,
            uuid4() if change == "entry" else entry,
            2 if change == "period" else 1,
            2 if change == "version" else 1,
        )
    assert not provider_calls


@pytest.mark.parametrize("mode", ["late", "redirect", "failure", "index", "model", "empty"])
def test_reject_response_without_substitution_or_logging(
    approved: tuple[ScanClaim, UUID], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Reject ambiguous response identity and discard an in-flight result on revocation."""
    claim, entry = approved
    calls = []

    async def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if mode == "late":
            FolderPermissions(claim.jobs.db).revoke(claim.request.grant_uid)
        if mode == "redirect":
            return httpx.Response(307, headers={"Location": "https://different.example"})
        if mode == "failure":
            raise httpx.ReadTimeout("private item")
        return httpx.Response(
            200,
            json={
                "model": "wrong" if mode == "model" else "encoder",
                "data": [{"index": int(mode == "index"), "embedding": [0, 0] if mode == "empty" else [0.5, 1.0]}],
            },
        )

    _transport(monkeypatch, respond)
    with pytest.raises(FolderConflict) as error:
        _embed(claim, entry)
    assert "private item" not in str(error.value)
    assert [str(call.url) for call in calls] == [ENDPOINT]
    assert json.loads(calls[0].content) == {"model": "encoder", "input": ["private item"]}


def test_preview_grant_ends_on_sample_completion_cancel_failure_or_timeout(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, provider_calls: ProviderCalls
) -> None:
    """Each grant binds exactly one sample and at most its own full preview."""
    item = UUID(_add(db, _source(db, "preview")).uid)
    draft = _draft(Scope(mode="all"))
    service = FolderService(db)
    for action in ("sample", "complete", "cancel", "fail", "timeout"):
        if action == "timeout":
            monkeypatch.setattr(folder_grants, "PREVIEW_TTL", timedelta(seconds=-1))
        uid = _approval(db, draft, purpose="preview", future=False)
        if action != "timeout":
            preview = service.preview(draft, None, action != "sample", grant_uid=uid)
            if preview.operation_uid:
                claim = _claim(db)
                assert _embed(claim, item, period=0) == [[0.5, 1.0]]
                if action == "complete":
                    assert claim.batch().state == "ready"
                elif action == "cancel":
                    claim.jobs.cancel(preview.operation_uid)
                else:
                    claim.fail("folder_provider_unavailable")
                with pytest.raises(FolderConflict):
                    _embed(claim, item, period=0)
        with pytest.raises(FolderConflict):
            service.preview(draft, None, False, grant_uid=uid)
        with pytest.raises(FolderConflict):
            service.save(draft, None, grant_uid=uid)
    # Four immediate previews, three explicit probes, one completed full scan.
    assert len(provider_calls) == 8


def test_grant_preserves_dynamic_selector_and_disallows_expansion(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, provider_calls: ProviderCalls
) -> None:
    """A fresh group path qualifies under its own new period. A broader selector never does."""
    source = _source(db, "new")
    article = UUID(_add(db, source).uid)
    group = db.create_group("Selected", None, None)
    draft = _draft(Scope(group_uids=[group.uid]))
    uid = _approval(db, draft)
    service = FolderService(db)
    with pytest.raises(FolderConflict):
        service.save(_draft(Scope(mode="all")), None, grant_uid=uid)
    folder = service.save(draft, None, grant_uid=uid)
    old = _claim(db)
    with pytest.raises(FolderConflict):
        _embed(old, article)
    db.set_source_groups(source.id, [group.id])
    with pytest.raises(FolderConflict):
        _embed(old, article)
    current = _claim(db)
    assert current.request.folder_uid == folder.uid and current.request.grant_uid == uid
    assert _embed(current, article) == [[0.5, 1.0]]
    assert len(provider_calls) == 1


def test_historical_bounds_and_future_arrivals_are_separate(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, provider_calls: ProviderCalls
) -> None:
    """Historical approval does not expand through a later edit or a job that runs after arrival."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import History

    source = _source(db, "actual")
    article = UUID(_add(db, source).uid)
    draft = _draft(Scope(mode="all"))
    service = FolderService(db)
    narrow = draft.model_copy(update={"history": History(mode="future")})
    future = _approval(db, narrow)
    with pytest.raises(FolderConflict):
        service.save(draft, None, grant_uid=future)
    service.save(narrow, None, grant_uid=future)
    with pytest.raises(FolderConflict):
        _embed(_claim(db), article)
    uid = _approval(db, draft, future=False)
    service.save(draft, None, grant_uid=uid)
    history = _claim(db)
    new = UUID(_add(db, source, "later").uid)
    with pytest.raises(FolderConflict):
        _embed(history, new)
    assert _embed(history, article) == [[0.5, 1.0]]
    assert len(provider_calls) == 1


def test_browser_cannot_choose_a_destination_or_opt_in_implicitly(
    clients: tuple[TestClient, TestClient], registry: EmbeddingsConfig
) -> None:
    """Require a deliberate, current, owner-scoped disclosure."""
    http, _ = clients
    (provider,) = http.get(FOLDERS + "/providers").json()
    body = {
        "draft": _draft(Scope(mode="all")).model_dump(mode="json"),
        "purpose": "preview",
        "allow_future": False,
        "provider_id": provider["id"],
        "fields": ["title"],
    }
    for extra in (
        {},
        {"approved": 1},
        {"approved": False},
        {"approved": True, "allow_future": True},
        {"approved": True, "endpoint": ENDPOINT},
        {"approved": True, "fields": ["url"]},
    ):
        assert http.post(FOLDERS + "/grants", json={**body, **extra}).status_code == 422
    registry.providers[0].api_url = "https://new.example/v1/embeddings"
    assert http.post(FOLDERS + "/grants", json={**body, "approved": True}).status_code == 409
    registry.providers[0].api_url = "https://user:secret@example.com/embeddings?credential=sample"
    assert http.get(FOLDERS + "/providers").json() == []
    registry.providers[0].api_url = "https://approved.example/private-key/v1/embeddings"
    assert http.get(FOLDERS + "/providers").json() == []


def test_renewal_stays_on_the_same_folder_and_fences_the_old_lease(
    approved: tuple[ScanClaim, UUID],
    provider_calls: ProviderCalls,
) -> None:
    """A rename preserves permission. A new affirmative choice supersedes it, even with identical rules."""
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    claim, item = approved
    db = claim.jobs.db
    service = FolderService(db)
    folder = service.get(claim.request.folder_uid)
    edit = _edit(folder, name="New label")
    renamed = service.save(edit, folder.revision)
    assert service.summary(folder.uid).grant_uid == claim.request.grant_uid
    assert _embed(claim, item)
    permissions = FolderPermissions(db)
    (choice,) = permissions.providers()
    request = GrantRequest(
        draft=edit,
        purpose="ongoing",
        approved=True,
        provider_id=choice.id,
        fields=["title"],
        allow_future=True,
        expected_revision=renamed.revision,
    )
    grant = permissions.issue(request)
    service.save(edit, renamed.revision, grant_uid=grant.uid)
    assert service.summary(folder.uid).grant_uid == grant.uid
    with pytest.raises(FolderConflict):
        _embed(claim, item)
    assert _embed(_claim(db), item)
    assert len(provider_calls) == 2


def test_revoke_during_preflight_stops_the_attempt(
    approved: tuple[ScanClaim, UUID], monkeypatch: pytest.MonkeyPatch, provider_calls: ProviderCalls
) -> None:
    """The last authority check must happen after potentially blocking policy and connection setup."""
    claim, entry = approved
    original = folder_embeddings._avalidate_egress_or_raise

    async def preflight_then_revoke(url: str) -> None:
        await original(url)
        FolderPermissions(claim.jobs.db).revoke(claim.request.grant_uid)

    monkeypatch.setattr(folder_embeddings, "_avalidate_egress_or_raise", preflight_then_revoke)
    with pytest.raises(FolderConflict):
        _embed(claim, entry)
    assert not provider_calls


def test_revoke_blocks_publication_and_retries_of_a_queued_generation(
    approved: tuple[ScanClaim, UUID], provider_calls: ProviderCalls
) -> None:
    """A result already staged for publication cannot outlive its permission."""
    claim, entry = approved
    assert _embed(claim, entry)
    assert claim.batch().state == "ready"
    FolderPermissions(claim.jobs.db).revoke(claim.request.grant_uid)
    assert not claim.publish()
    claim.fail("folder_permission_required")
    claim.jobs.retry(claim.request.scan_uid)
    retry = _claim(claim.jobs.db)
    with pytest.raises(FolderConflict):
        _embed(retry, entry)
    assert len(provider_calls) == 1


def test_immediate_sample_and_saved_filing_preview_require_their_own_permission(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, provider_calls: ProviderCalls
) -> None:
    """Only the sample can run without a worker lease, and only during its own preview."""
    from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    item = UUID(_add(db, _source(db, "filing")).uid)
    draft = _draft(Scope(mode="all")).model_copy(update={"file_on_match": True})
    service = FolderService(db)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    first = _claim(db)
    first.batch()
    assert first.publish()
    with pytest.raises(FolderConflict):
        service.filing_preview(folder.uid, 1, grant_uid=first.request.grant_uid)
    saved = _edit(folder)
    uid = _approval(db, saved, purpose="preview", future=False)
    service.filing_preview(folder.uid, 1, grant_uid=uid)
    filing = _claim(db)
    assert filing.request.draft is None and _embed(filing, item)
    assert filing.batch().state == "ready"
    sample = _approval(db, saved, purpose="preview", future=False)
    original = FolderScanner.scan
    observed = []

    def scan(scanner: FolderScanner, request: ScanRequest, *args: Any) -> Any:
        batch = EmbedRequest.for_scan(request, [EmbedEntry(item, 1, 1)], operation="similarity")
        observed.append((request, batch))
        return original(scanner, request, *args)

    monkeypatch.setattr(FolderScanner, "scan", scan)
    service.preview(saved, item, False, grant_uid=sample)
    request, batch = observed[0]
    with pytest.raises(FolderConflict):
        asyncio.run(FolderEmbeddings(db, request).embed(batch))
    # Initial publication, explicit probe, saved-only preview, immediate preview.
    assert len(provider_calls) == 4


@pytest.mark.parametrize("purpose,future", [("preview", False), ("ongoing", False), ("ongoing", True)])
def test_intervening_article_requires_approved_history(
    db: WatchlistsDatabase,
    registry: EmbeddingsConfig,
    provider_calls: ProviderCalls,
    purpose: str,
    future: bool,
) -> None:
    """Post-save arrivals are history by the time a later permission is issued."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import History
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _edit

    source = _source(db, "intervening")
    history = History(mode="range", start="2001-01-01T00:00:00Z", end="2001-02-01T00:00:00Z")
    draft = _draft(Scope(mode="all")).model_copy(update={"history": history, "file_on_match": True})
    service = FolderService(db)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    initial = _claim(db)
    item = UUID(_add(db, source).uid)
    initial.batch()
    assert initial.publish()
    assert len(provider_calls) == 1
    provider_calls.clear()
    saved = _edit(folder)
    uid = _approval(db, saved, purpose=purpose, future=future)
    if purpose == "preview":
        service.filing_preview(folder.uid, 1, grant_uid=uid)
    else:
        service.save(saved, 1, grant_uid=uid)
    claim = _claim(db)
    assert claim.request.grant_uid == uid
    with pytest.raises(FolderConflict):
        _embed(claim, item)
    assert not provider_calls
    if future:
        fresh = UUID(_add(db, source, "new arrival").uid)
        assert _embed(claim, fresh)
        assert len(provider_calls) == 1


@pytest.mark.parametrize("phase", ["preflight", "response"])
def test_immediate_sample_rechecks_account(
    db: WatchlistsDatabase,
    clients: tuple[TestClient, TestClient],
    registry: EmbeddingsConfig,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """A user deactivated during the HTTP handler loses authority to send or accept a response."""
    _add(db, _source(db, "sample"))
    draft = _draft(Scope(mode="all"))
    uid = _approval(db, draft, purpose="preview", future=False)
    enabled = True
    checks = []
    calls = []

    async def account(owner: int) -> bool:
        assert owner == int(db.user_id)
        checks.append(asyncio.get_running_loop())
        return enabled

    async def preflight(url: str) -> None:
        nonlocal enabled
        if phase == "preflight":
            enabled = False

    async def send(request: httpx.Request) -> httpx.Response:
        nonlocal enabled
        calls.append(request)
        enabled = False
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 1.0]}]})

    _transport(monkeypatch, send)
    monkeypatch.setattr(folder_access, "active_owner", account)
    monkeypatch.setattr(folder_embeddings, "_avalidate_egress_or_raise", preflight)
    response = clients[0].post(FOLDERS + "/preview", params={"grant_uid": str(uid)}, json=draft.model_dump(mode="json"))
    assert response.status_code == 409 and response.json()["detail"] == "folder_permission_required"
    assert len(calls) == (1 if phase == "response" else 0)
    assert len(checks) >= 2 and len(set(checks)) == 1
    assert not checks[0].is_closed(), "the AuthNZ loop must outlive the scanner's private event loop"


@pytest.mark.parametrize("single_user", [False, True])
def test_plain_sample_never_probes_provider_account(
    clients: tuple[TestClient, TestClient], monkeypatch: pytest.MonkeyPatch, single_user: bool
) -> None:
    """The ordinary authenticated deterministic path performs no embedding preflight."""
    probes = []

    def mode() -> bool:
        probes.append(single_user)
        return single_user

    monkeypatch.setattr(folder_access, "is_single_user_mode", mode)
    draft = _plain(Scope(mode="all"))
    response = clients[0].post(FOLDERS + "/preview", json=draft.model_dump(mode="json"))
    assert response.status_code == 200
    assert not probes


def _offline_model(root: Path) -> None:
    """Create real local assets without disturbing the suite's shared audio dependency stubs."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    BertTokenizerFast().save_pretrained(root)
    BertModel(
        BertConfig(vocab_size=16, hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1)
    ).save_pretrained(root)

    async def guard() -> None:
        raise AssertionError("offline encoder should never contact the network")

    folder_embeddings.settings = {"EMBEDDING_CONFIG": {"model_dir": str(root.parent)}}
    provider = ProviderConfig(name="huggingface", models=[root.name], api_key="fixture")
    folder_embeddings._load_local.cache_clear()
    for owner in ("124", "124", "125"):
        target = folder_embeddings._target(owner, provider, root.name)
        executor = folder_embeddings._PinnedExecutor(target, guard)
        vectors = asyncio.run(
            executor.create(["Physics", "Research"], provider="huggingface", model=root.name, dimensions=None)
        )
        assert len(vectors) == 2 and all(len(vector) == 8 and any(vector) for vector in vectors)
    reuse = folder_embeddings._load_local.cache_info()
    assert (reuse.hits, reuse.misses) == (1, 2)


def test_installed_local_transformer_is_offline_even_on_failure(
    db: WatchlistsDatabase,
    registry: EmbeddingsConfig,
    provider_calls: ProviderCalls,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use an isolated interpreter for the real encoder. This suite stubs torch and transformers."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        pool.submit(_offline_model, tmp_path / "tiny").result(timeout=90)
    monkeypatch.setitem(folder_embeddings.settings, "EMBEDDING_CONFIG", {"model_dir": str(tmp_path)})
    registry.providers.append(ProviderConfig(name="huggingface", models=["tiny"], api_key="fixture"))
    local, remote = FolderPermissions(db).providers()
    assert local.local and local.endpoint is None and not remote.local
    item = UUID(_add(db, _source(db, "local")).uid)
    request = ScanRequest(mode="sample", draft=_draft(Scope(mode="all")))
    batch = EmbedRequest.for_scan(request, [EmbedEntry(item, 0, 1)], operation="similarity")
    embeddings = FolderEmbeddings(db, request)

    def fail(*args: Any) -> None:
        raise RuntimeError("private item")

    monkeypatch.setattr(folder_embeddings, "_encode", fail)
    with pytest.raises(FolderConflict, match="folder_provider_unavailable"):
        asyncio.run(embeddings.embed(batch))
    assert not provider_calls


@pytest.mark.asyncio
async def test_deactivated_owner_stops_worker_before_http(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, monkeypatch: pytest.MonkeyPatch, provider_calls: ProviderCalls
) -> None:
    """Revalidate the account on the AuthNZ loop after building an otherwise permitted request."""
    from tldw_Server_API.app.services import smart_folder_jobs_worker as worker

    item = UUID(_add(db, _source(db, "owner")).uid)
    draft = _draft(Scope(mode="all"))
    FolderService(db).save(draft, None, grant_uid=_approval(db, draft))
    loop = asyncio.get_running_loop()
    checks = iter([True, True, False])

    async def active(owner: int) -> bool:
        assert asyncio.get_running_loop() is loop
        return next(checks)

    def step(claim: ScanClaim, owner: int) -> bool:
        _embed(claim, item)
        return True

    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda owner: db))
    monkeypatch.setattr(folder_access, "active_owner", active)
    monkeypatch.setattr(worker, "_step", step)
    jobs = FolderJobs(db)
    with pytest.raises(worker.ScanError, match="folder_permission_required"):
        await worker.handle_folder_job(_take(jobs.manager, "deactivated"))
    assert not provider_calls


@pytest.mark.parametrize("watchlist", [False, True])
def test_restore_never_revives_direct_or_pending_consent(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, provider_calls: ProviderCalls, watchlist: bool
) -> None:
    """Delete and restore the exact same selector between approval and processing."""
    source = _source(db, "direct")
    selected = db.get_watchlist(db.list_source_watchlist_ids(source.id)[0])
    article = UUID(_add(db, source).uid)
    draft = _draft(Scope(watchlist_uids=[selected.uid]) if watchlist else Scope(source_uids=[source.uid]))
    service = FolderService(db)
    pending = _approval(db, draft)
    folder = service.save(draft, None, grant_uid=_approval(db, draft))
    _claim(db)
    if watchlist:
        db.delete_watchlist(selected.id)
        db.restore_watchlist(selected.id)
    else:
        db.delete_source_reversible(source.id, undo_window_seconds=600)
        db.restore_source(source.id)
    with pytest.raises(FolderConflict, match="stale_folder_scan"):
        _claim(db)
    current = _claim(db)
    assert current.request.folder_uid == folder.uid
    with pytest.raises(FolderConflict):
        _embed(current, article, period=2)
    with pytest.raises(FolderConflict):
        service.save(draft, None, grant_uid=pending)
    new_article = UUID(_add(db, source, "after restore").uid)
    with pytest.raises(FolderConflict):
        _embed(current, new_article, period=2)
    assert not provider_calls
    edit = draft.model_copy(update={"uid": folder.uid})
    service.save(edit, 1, grant_uid=_approval(db, edit))
    assert _embed(_claim(db), new_article, period=2) == [[0.5, 1.0]]
    assert len(provider_calls) == 1


@pytest.mark.parametrize("timing", ["before_sample", "before_worker", "before_dispatch"])
def test_preview_consent_freezes_retained_sources_at_issue(
    db: WatchlistsDatabase, registry: EmbeddingsConfig, provider_calls: ProviderCalls, timing: str
) -> None:
    """A feed's retained history predates consent, but its group membership does not."""
    first, added = _source(db, "first"), _source(db, "added")
    article = UUID(_add(db, first).uid)
    _add(db, added)
    group = db.create_group("Preview", None, None)
    db.set_source_groups(first.id, [group.id])
    draft = _draft(Scope(group_uids=[group.uid]))
    grant = _approval(db, draft, purpose="preview", future=False)
    service = FolderService(db)
    if timing == "before_sample":
        db.set_source_groups(added.id, [group.id])
        with pytest.raises(FolderConflict):
            service.preview(draft, article, True, grant_uid=grant)
        assert not provider_calls
        return
    service.preview(draft, article, True, grant_uid=grant)
    claim = _claim(db)
    db.set_source_groups(added.id, [group.id])
    with pytest.raises(FolderConflict):
        if timing == "before_worker":
            claim.batch()
        else:
            _embed(claim, article, period=0)
    assert len(provider_calls) == 1
