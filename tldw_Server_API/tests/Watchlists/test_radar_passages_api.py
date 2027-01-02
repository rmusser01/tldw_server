"""Mounted Radar inspection routes against a private, versioned Media database."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import research_radar as routes
from tldw_Server_API.app.core.DB_Management.media_db.api import create_document_version
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory
from tldw_Server_API.app.core.Third_Party import firecrawl_research
from tldw_Server_API.app.core.Watchlists import academic_handoff
from tldw_Server_API.tests.Watchlists.test_radar_api import API
from tldw_Server_API.tests.Watchlists.test_radar_api import client as client
from tldw_Server_API.tests.Watchlists.test_radar_exploration_api import STALE
from tldw_Server_API.tests.Watchlists.test_radar_exploration_api import catalog as catalog

pytestmark = pytest.mark.integration
QUESTION = {"source": "local", "question": "What was the maize yield?"}
REMOTE = {"source": "firecrawl", "question": "yield"}
TEXT = "🌽 Trial 2026.\n\nMaize yield rose by 3%.\n\nSee appendix."
META = json.dumps({"doi": "10.1234/study1"})


@pytest.fixture
def library(client, catalog, tmp_path, monkeypatch):
    _, _, path = catalog
    factory = MediaDbFactory.for_sqlite_path(str(tmp_path / "media.db"), "7")
    media = factory.for_request()
    app = client.app
    app.state.permissions = ["media.read"]

    async def principal(request: Request):
        request.state._api_key_scope = app.state.scope
        return SimpleNamespace(user_id=7, kind="user", roles=[], permissions=app.state.permissions, api_key_id=7)

    app.dependency_overrides[auth_deps.get_auth_principal] = principal
    app.dependency_overrides[routes.get_media_db_for_user] = lambda: media
    monkeypatch.setattr(academic_handoff, "_media_allowed", lambda owner, **kw: "media.read" in app.state.permissions)
    reader = AsyncMock(
        return_value={
            "success": True,
            "paperId": "42",
            "paper": {"paperId": "42", "ids": {"doi": ["10.1234/study1"]}},
            "query": "yield",
            "passages": [{"text": "Trial yield", "score": 0.5}],
        }
    )
    monkeypatch.setattr(firecrawl_research, "read_paper", reader)
    monkeypatch.setattr(firecrawl_research, "inspection_enabled", lambda: True)
    try:
        yield SimpleNamespace(media=media, path=path + "/inspect", reader=reader)
    finally:
        media.release_context_connection()
        factory.close()


def add_paper(lib):
    key, _, _ = lib.media.add_media_with_keywords(
        title="Local maize", media_type="pdf", content=TEXT, keywords=[], safe_metadata=META
    )
    return key


def test_local_only_exact_locator_and_revalidation(client, library):
    key = add_paper(library)
    reply = client.post(library.path, json=QUESTION)
    assert reply.status_code == 200, reply.text
    assert reply.headers["cache-control"] == "no-store"
    result = reply.json()
    assert result["source"] == "local" and result["verified_count"] == 1 and result["retrieved_at"]
    (item,) = result["items"]
    loc = item["locator"]
    assert item["verified"] and loc["media_id"] == key and loc["version_number"] == 1
    assert TEXT[loc["start"] : loc["end"]] == item["excerpt"] == "Maize yield rose by 3%."
    check = library.path + "/resolve"
    assert client.post(check, json=loc).json()["items"] == [item]
    for change in ({"start": 0}, {"digest": "0" * 64}, {"media_id": key + 1}, {"version_number": 2}):
        assert client.post(check, json={**loc, **change}).status_code == 404
    assert client.post(check, json={**loc, "excerpt": "forged"}).status_code == 422
    client.app.state.permissions = []
    assert client.post(check, json=loc).status_code == 403
    client.app.state.permissions = ["media.read"]
    create_document_version(library.media, key, content="Replacement maize yield", safe_metadata=META)
    assert client.post(check, json=loc).status_code == 404
    library.reader.assert_not_awaited()


def test_saved_analysis_keeps_passages_available(client, library):
    """Offsets come from the current version, and a quote held from an earlier version must be read again."""
    key = add_paper(library)
    held = client.post(library.path, json=QUESTION).json()["items"][0]
    create_document_version(library.media, key, content=TEXT, analysis_content="Summary")
    (item,) = client.post(library.path, json=QUESTION).json()["items"]
    assert item["excerpt"] == held["excerpt"] and item["locator"]["version_number"] == 2
    check = library.path + "/resolve"
    assert client.post(check, json=item["locator"]).json()["items"] == [item]
    assert client.post(check, json=held["locator"]).status_code == 404
    create_document_version(library.media, key, content="Replacement maize yield")
    assert client.post(library.path, json=QUESTION).json()["status"] == "unavailable"


def test_unavailable_and_no_match_do_not_fall_back_or_import(client, library):
    assert client.post(library.path, json=QUESTION).json()["status"] == "unavailable"
    add_paper(library)
    result = client.post(library.path, json={**QUESTION, "question": "salinity"}).json()
    assert result["status"] == "no_match" and not result["items"]
    library.reader.assert_not_awaited()


def test_scoped_and_minimal_requests(client, library):
    assert client.post(library.path, json=REMOTE, headers=STALE).status_code == 412
    for invalid in (
        {"question": " "},
        {"question": "q" * 257},
        {"source": "web"},
        {"seed_id": "1"},
        {"url": "a"},
        {"owner_id": 7},
        {"media_id": 42},
    ):
        assert client.post(library.path, json={**REMOTE, **invalid}).status_code == 422
    assert client.post(library.path, json={"question": "yield"}).status_code == 422
    client.app.state.scope = ["write"]
    assert client.post(library.path, json=REMOTE).status_code == 403
    client.app.state.scope = ["read"]
    client.app.state.permissions = []
    assert client.post(library.path, json=QUESTION).status_code == 403
    assert client.post(library.path, json=REMOTE).status_code == 403
    library.reader.assert_not_awaited()


def test_external_is_independent_and_explicit(client, library, monkeypatch):
    assert client.get(API + "/monitors").json()["settings"]["external_passages_enabled"]
    result = client.post(library.path, json=REMOTE).json()
    assert result["items"][0]["verified"] is False and result["verified_count"] == 0
    assert result["paper_id"] == "42" and result["seed_id"] == "doi:10.1234/study1"
    assert result["items"][0]["locator"] is None
    library.reader.assert_awaited_once_with(seed_id="doi:10.1234/study1", question="yield", limit=4)
    monkeypatch.setattr(firecrawl_research, "inspection_enabled", lambda: False)
    assert client.post(library.path, json=REMOTE).status_code == 404
    assert client.post(library.path, json=QUESTION).json()["status"] == "unavailable"
    library.reader.assert_awaited_once()


def test_remote_errors_and_midflight_revocation(client, library):
    for code in (429, 502, 503, 504):
        library.reader.side_effect = firecrawl_research.FirecrawlError(code)
        result = client.post(library.path, json=REMOTE)
        assert result.status_code == code and "yield" not in result.text
    library.reader.side_effect = firecrawl_research.FirecrawlError(404)
    assert client.post(library.path, json=REMOTE).json()["status"] == "unavailable"

    async def revoke(**kwargs):
        client.app.state.permissions = []
        return library.reader.return_value

    library.reader.side_effect = revoke
    result = client.post(library.path, json=REMOTE)
    assert result.status_code == 403 and "Trial yield" not in result.text


@pytest.mark.parametrize(
    ("suffix", "body"),
    [
        ("", {"question": "private question"}),
        ("", {"source": "local", "question": "private question" * 30}),
        ("/resolve", {"excerpt": "private quote"}),
        ("", {"source": "firecrawl", "question": "private question", "unknown": True}),
    ],
)
def test_reader_validation_never_echoes_private_input(client, library, suffix, body):
    response = client.post(library.path + suffix, json=body)
    assert response.status_code == 422
    assert "private" not in response.text
    library.reader.assert_not_awaited()


def test_exploration_validation_does_not_echo_intent(client, catalog):
    response = client.post(catalog[2] + "/explore", json={"intent": "private intent"})
    assert response.status_code == 422
    assert "private" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("identifier", "available"), [("2401.12345", False), ("2401.12345v3", True), ("2401.12345v2", False)]
)
async def test_pinned_paper_requires_positive_revision_match(tmp_path, identifier, available):
    from tldw_Server_API.app.core.Watchlists.academic_passages import _document

    factory = MediaDbFactory.for_sqlite_path(str(tmp_path / "media.db"), "7")
    media = factory.for_request()
    try:
        media.add_media_with_keywords(
            title="Study",
            media_type="pdf",
            content="Yield",
            keywords=[],
            safe_metadata=json.dumps({"arxiv_id": identifier}),
        )
        record = {"provider": "arxiv", "aliases": {"arxiv": "2401.12345"}, "provider_ids": {"arxiv_id": "2401.12345v3"}}
        assert (await _document(media, record) is not None) is available
    finally:
        media.release_context_connection()
        factory.close()


def test_purged_membership_cannot_resolve_held_quote(client, catalog, library):
    from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore

    db, monitor, _ = catalog
    add_paper(library)
    held = client.post(library.path, json=QUESTION).json()["items"][0]["locator"]
    store = RadarStore(db)
    store.change(monitor["id"], 1, monitor["spec"], "deleted")
    store.purge(monitor["id"], 2)
    assert client.post(library.path + "/resolve", json=held).status_code == 404
    assert client.post(library.path, json=REMOTE).status_code == 404
    library.reader.assert_not_awaited()


def test_local_inspection_signals_omitted_windows(client, library):
    """A limited result set must not imply that all matches were displayed."""
    library.media.add_media_with_keywords(
        title="Trial results",
        media_type="pdf",
        content="\n".join(f"Yield {i}" for i in range(10)),
        keywords=[],
        safe_metadata=META,
    )
    result = client.post(library.path, json=QUESTION).json()
    assert [item["excerpt"] for item in result["items"]] == [f"Yield {i}" for i in range(4)]
    assert result["verified_count"] == 4 and result["truncated"]


@pytest.mark.asyncio
async def test_replacement_must_prove_pinned_revision_independent_of_original_url(tmp_path):
    from tldw_Server_API.app.core.Watchlists.academic_passages import _document

    factory = MediaDbFactory.for_sqlite_path(str(tmp_path / "media.db"), "7")
    media = factory.for_request()
    try:
        key, _, _ = media.add_media_with_keywords(
            title="Paper",
            media_type="pdf",
            url="https://arxiv.org/pdf/2401.12345v3",
            content="Original",
            keywords=[],
            safe_metadata=json.dumps({"arxiv_id": "2401.12345v3"}),
        )
        record = {"provider": "arxiv", "aliases": {"arxiv": "2401.12345"}, "provider_ids": {"arxiv_id": "2401.12345v3"}}
        assert await _document(media, record)
        create_document_version(media, key, content="Later draft", safe_metadata=json.dumps({"arxiv_id": "2401.12345"}))
        assert await _document(media, record) is None
    finally:
        media.release_context_connection()
        factory.close()


@pytest.mark.parametrize("legacy", [{"provider_ids": ["legacy"]}, {"openalex_id": 12}])
def test_unusable_legacy_metadata_fails_closed(client, library, legacy):
    library.media.add_media_with_keywords(
        title="Paper",
        media_type="pdf",
        content="Yield",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/study1", **legacy}),
    )
    result = client.post(library.path, json=QUESTION)
    assert result.status_code == 200
    assert result.json()["status"] == "unavailable"
    library.reader.assert_not_awaited()


def test_nested_doi_conflict_must_not_verify_a_local_passage(client, library):
    """A matching top-level DOI cannot hide a conflicting provider identifier."""
    library.media.add_media_with_keywords(
        title="Ambiguous",
        media_type="pdf",
        content="Maize yield",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/study1", "provider_ids": {"doi": "10.1234/other"}}),
    )
    result = client.post(library.path, json=QUESTION)
    assert result.json()["status"] == "unavailable"
    library.reader.assert_not_awaited()
