"""Recover durable Radar observations through the real Discovery and Media boundaries."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import BackgroundTasks

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import create_document_version, permanently_delete_item
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory, MediaDbSession
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Ingestion_Media_Processing import research_discovery_handoff as discovery
from tldw_Server_API.app.core.Third_Party import Arxiv, OpenAlex

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def observation(number: int) -> dict[str, Any]:
    """Construct retained evidence with deliberately stale links."""
    return {
        "provider": "openalex",
        "record_id": f"W{number}",
        "aliases": {"doi": f"10.1234/p{number}", "openalex": f"W{number}"},
        "provider_ids": {"openalex_id": f"https://openalex.org/W{number}"},
        "url": "https://old.example/paper.pdf",
        "metadata": {"pdf_url": "https://old.example/paper.pdf"},
    }


def paper(number: int) -> dict[str, Any]:
    """Return fresh upstream metadata with explicit permission."""
    return {
        "id": f"https://openalex.org/W{number}",
        "title": f"Paper {number}",
        "doi": f"https://doi.org/10.1234/p{number}",
        "open_access": {"is_oa": True},
        "best_oa_location": {"is_oa": True, "pdf_url": f"https://fresh.example/{number}.pdf"},
    }


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ResearchSessionsDB:
    """Keep snapshots isolated, including the second read at selection time."""
    monkeypatch.setattr(DatabasePaths, "get_research_sessions_db_path", lambda owner: tmp_path / f"{owner}.db")
    return ResearchSessionsDB.for_user("42")


@pytest.fixture
def media_database(tmp_path: Path) -> Iterator[MediaDbSession]:
    """Use the request-scoped Media session issued for the authenticated user."""
    factory = MediaDbFactory.for_sqlite_path(str(tmp_path / "media.db"), "42")
    session = factory.for_request()
    try:
        yield session
    finally:
        session.release_context_connection()
        factory.close()


async def run(db: Any, records: list[dict[str, Any]], **options: Any) -> list[Any]:
    """Import from the authenticated owner without any URL or owner selector."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.radar_handoff import import_radar_media

    return await import_radar_media(
        records,
        db=db,
        current_user=SimpleNamespace(id=42),
        usage_log=None,
        request=None,
        background_tasks=BackgroundTasks(),
        **options,
    )


async def test_reuse_only_matches_exact_identifiers_and_rechecks_receipt(
    media_database: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing, unrelated and deleted media receipts never authorize an unconfirmed download."""
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kw: pytest.fail("unconfirmed provider call"))
    existing, _, _ = media_database.add_media_with_keywords(
        title="Existing",
        media_type="pdf",
        content="Stored paper",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/p1", "provider_ids": {"openalex_id": "https://openalex.org/W1"}}),
    )
    by_provider = {**observation(1), "aliases": {"openalex": "W1"}}
    outcomes = await run(
        media_database,
        [
            observation(1),
            {**by_provider, "existing_media_id": existing},
            observation(2),
            {**observation(2), "existing_media_id": existing},
            {**observation(1), "existing_media_id": 487},
            {**observation(2), "existing_media_id": 487},
        ],
        allow_download=False,
    )
    assert [(item.status, item.media_id) for item in outcomes] == [
        ("existing", existing),
        ("existing", existing),
        ("failed", None),
        ("restricted", None),
        ("existing", existing),
        ("failed", None),
    ]
    assert outcomes[2].reason == "confirmation_required"
    assert outcomes[3].reason is None
    assert outcomes[5].reason == "media_removed"


async def test_expired_preview_mixed_selection_and_retry(
    media_database: Any,
    session: ResearchSessionsDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only permitted candidates reach the PDF pipeline in bounded owner snapshots."""
    expired = session.create_discovery_snapshot(
        owner_user_id="42",
        query="old",
        request_json={},
        response_json={},
        effective_config_json={},
        catalog_version="old",
        retention_hours=-48,
    )
    assert session.get_discovery_snapshot(expired.id, owner_user_id="42") is None
    existing, _, _ = media_database.add_media_with_keywords(
        title="Existing",
        media_type="pdf",
        content="Stored paper",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/p8"}),
    )
    upstream = []

    def fetch(**options: Any) -> dict[str, Any]:
        number = int(options["url"].split("/works/W")[1])
        upstream.append(number)
        result = paper(number)
        if number == 2:
            result["open_access"] = {"is_oa": False}
        if number == 4:
            result.pop("best_oa_location")
        return result

    batches = []
    resolve = discovery.resolve_discovery_selections

    def capture(**options: Any) -> Any:
        resolved = resolve(**options)
        batches.append((options["discovery_id"], len(resolved)))
        return resolved

    downloaded = []

    async def persist(**options: Any) -> dict[str, Any]:
        form = options["form_data"]
        assert not form.perform_analysis and not form.perform_claims_extraction and not form.generate_embeddings
        assert options["allowed_download_content_types"] == {"application/pdf"}
        results = []
        for url in form.urls:
            downloaded.append(url)
            metadata = options["trusted_source_metadata_by_url"][url]
            media_id, _, _ = media_database.add_media_with_keywords(
                title=metadata["title"],
                content=f"Full text {url}",
                media_type="pdf",
                url=url,
                safe_metadata=json.dumps(metadata),
                keywords=[],
            )
            results.append({"status": "Success", "db_id": media_id, "input_ref": url})
        return {"results": results}

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    monkeypatch.setattr(discovery, "resolve_discovery_selections", capture)
    monkeypatch.setattr(discovery, "add_media_persist", persist)
    records = [observation(i) for i in range(1, 10)]
    outcomes = await run(media_database, records)
    assert [item.status for item in outcomes] == [
        "added",
        "restricted",
        "added",
        "metadata_only",
        "added",
        "added",
        "added",
        "existing",
        "added",
    ]
    assert outcomes[7].media_id == existing and 8 not in upstream
    assert downloaded == [f"https://fresh.example/{i}.pdf" for i in [1, 3, 5, 6, 7, 9]]
    assert [size for _, size in batches] == [5, 1]
    for snapshot_id, _ in batches:
        assert snapshot_id != expired.id
        assert session.get_discovery_snapshot(snapshot_id, owner_user_id="43") is None
        snapshot = session.get_discovery_snapshot(snapshot_id, owner_user_id="42")
        assert snapshot is not None
        assert "old.example" not in str(snapshot.response_json)
    upstream.clear()
    replay = await run(media_database, [observation(9), observation(1)])
    assert [(row.status, row.media_id) for row in replay] == [
        ("existing", outcomes[8].media_id),
        ("existing", outcomes[0].media_id),
    ]
    assert not upstream and len(downloaded) == 6


async def test_pinned_arxiv_and_individual_failures(
    media_database: Any,
    session: ResearchSessionsDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed version, mismatched DOI or failed request cannot rebind a paper or fail a neighbor."""

    def arxiv(revision: str, **kw: Any) -> tuple[dict[str, str], None]:
        assert revision == "2401.00001v3"
        return {"id": "2401.00001v4", "title": "Other", "pdf_url": "https://arxiv.org/pdf/2401.00001v4"}, None

    def fetch(**options: Any) -> dict[str, Any]:
        index = int(options["url"].split("/works/W")[1])
        result = paper(index)
        if index == 1:
            raise TimeoutError("private")
        if index == 2:
            result["doi"] = "10.1234/other"
        if index == 3:
            result["best_oa_location"]["pdf_url"] = "https://fresh.example/3.pdf?token=private"
        return result

    async def persist(**options: Any) -> dict[str, Any]:
        (url,) = options["form_data"].urls
        if url == "https://fresh.example/4.pdf":
            raise RuntimeError("private")
        assert url == "https://fresh.example/5.pdf"
        return {"results": [{"status": "Error", "input_ref": url, "error": "egress policy blocked"}]}

    monkeypatch.setattr(Arxiv, "get_arxiv_by_id", arxiv)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    monkeypatch.setattr(discovery, "add_media_persist", persist)
    records = [
        {
            "provider": "arxiv",
            "record_id": "2401.00001",
            "aliases": {"arxiv": "2401.00001"},
            "provider_ids": {"arxiv_id": "2401.00001v3"},
        },
        *(observation(i) for i in range(1, 6)),
    ]
    outcomes = await run(media_database, records)
    assert [item.status for item in outcomes] == ["failed", "failed", "failed", "restricted", "failed", "restricted"]
    assert "private" not in repr(outcomes)


async def test_arxiv_commit_lost_before_receipt_recovered_by_shared_doi(
    media_database: Any,
    session: ResearchSessionsDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted preprint save remains discoverable from a linked publication."""

    def arxiv(revision: str, **kw: Any) -> tuple[dict[str, str], None]:
        return {"id": revision, "title": "Preprint", "pdf_url": f"https://arxiv.org/pdf/{revision}"}, None

    saved = []

    async def interrupt(**options: Any) -> None:
        (url,) = options["form_data"].urls
        metadata = options["trusted_source_metadata_by_url"][url]
        media_id, _, _ = media_database.add_media_with_keywords(
            title=metadata["title"],
            media_type="pdf",
            content="Preprint text",
            url=url,
            keywords=[],
            safe_metadata=json.dumps(metadata),
        )
        saved.append(media_id)
        raise TimeoutError("response lost")

    monkeypatch.setattr(Arxiv, "get_arxiv_by_id", arxiv)
    monkeypatch.setattr(discovery, "add_media_persist", interrupt)
    preprint = {
        "provider": "arxiv",
        "aliases": {"arxiv": "2401.00001", "doi": "10.1234/p5"},
        "provider_ids": {"arxiv_id": "2401.00001v3"},
    }
    (original,) = await run(media_database, [preprint])
    assert original.status == "failed" and len(saved) == 1
    (recovered,) = await run(media_database, [observation(5)], allow_download=False)
    assert (recovered.status, recovered.media_id) == ("existing", saved[0])


async def test_incompatible_doi_blocks_reuse_even_with_matching_provider_id(media_database: Any) -> None:
    """Quarantined alias conflicts must not attach an unrelated paper."""
    media_database.add_media_with_keywords(
        title="Unrelated",
        media_type="pdf",
        content="Other",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/other", "provider_ids": {"openalex_id": "W1"}}),
    )
    (result,) = await run(media_database, [observation(1)], allow_download=False)
    assert (result.status, result.media_id) == ("restricted", None)


async def test_receipts_require_owner_and_current_version(media_database: Any) -> None:
    """Neither another owner's handle nor a superseded version can authorize access."""
    media_id, _, _ = media_database.add_media_with_keywords(
        title="Existing",
        media_type="pdf",
        content="Original",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/p1"}),
    )
    record = {**observation(1), "existing_media_id": media_id}
    media_database.client_id = "43"
    (other,) = await run(media_database, [record], allow_download=False)
    media_database.client_id = "42"
    create_document_version(media_database, media_id, content="Replacement", safe_metadata='{"doi":"10.1234/p2"}')
    (replaced,) = await run(media_database, [record], allow_download=False)
    assert [(item.status, item.media_id) for item in (other, replaced)] == [("restricted", None), ("restricted", None)]
    assert (other.reason, replaced.reason) == (None, "media_changed")


async def test_pdf_pipeline_does_not_invoke_visual_models(
    media_database: Any,
    session: ResearchSessionsDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a fleet with visual RAG enabled needs model consent beyond retrieval."""
    from unittest.mock import AsyncMock

    import pymupdf

    from tldw_Server_API.app.core.Ingestion_Media_Processing import download_utils, visual_ingestion
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    attempts = []

    async def download(**kwargs: Any) -> Path:
        assert kwargs["url"] == "https://fresh.example/1.pdf"
        path = Path(kwargs["target_dir"]) / "paper.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((52, 52), "The historical record of water quality measured in this trial.")
            pdf.save(path)
        return path

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kw: paper(1))
    quota = SimpleNamespace(check_quota=AsyncMock(return_value=(True, {})))
    monkeypatch.setattr("tldw_Server_API.app.services.storage_quota_service.get_storage_quota_service", lambda: quota)
    monkeypatch.setattr(download_utils, "download_url_async", download)
    monkeypatch.setattr("tldw_Server_API.app.core.Security.url_validation.assert_url_safe", lambda url: None)
    monkeypatch.setattr(visual_ingestion, "visual_rag_enabled", lambda: True)
    monkeypatch.setattr(PDF_Processing_Lib, "_run_pdf_vlm_analysis", lambda **kw: attempts.append("vlm"))
    (result,) = await run(media_database, [observation(1)])
    assert result.status == "added"
    assert "water quality" in media_database.get_media_by_id(result.media_id)["content"]
    assert not attempts


@pytest.mark.parametrize("scope", [{"visibility": "team"}, {"owner_user_id": 43}])
async def test_non_personal_media_is_never_receipted(media_database: Any, scope: dict[str, Any]) -> None:
    """A visible team copy or a different owner must never become a private import receipt."""
    media_database.add_media_with_keywords(
        title="Shared",
        media_type="pdf",
        content="Shared text",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/p1"}),
        **scope,
    )
    (result,) = await run(media_database, [observation(1)], allow_download=False)
    assert (result.status, result.media_id, result.reason) == ("restricted", None, None)


async def test_recheck_access_before_refresh_and_persistence(
    media_database: Any,
    session: ResearchSessionsDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not contact a provider after denial, or ingest after a revocation."""
    refreshed = []

    def fetch(**options: Any) -> dict[str, Any]:
        number = int(options["url"].split("/works/W")[1])
        refreshed.append(number)
        return paper(number)

    async def authorize(index: int) -> bool:
        if index == 0:
            raise PermissionError("revoked")
        return index == 1 and not refreshed

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    monkeypatch.setattr(discovery, "add_media_persist", lambda **kwargs: pytest.fail("download after revocation"))
    outcomes = await run(media_database, [observation(1), observation(2), observation(3)], authorize=authorize)
    assert refreshed == [2]
    assert [item.status for item in outcomes] == ["restricted"] * 3


async def test_bad_selection_does_not_block_sibling_in_same_snapshot(
    media_database: Any,
    session: ResearchSessionsDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed first candidate must not trigger a second provider request or block its sibling."""
    from tldw_Server_API.app.core.exceptions import ResearchDiscoveryValidationError

    resolve = discovery.resolve_discovery_selections
    snapshots = set()
    rejected = []

    def reject_first(**options: Any) -> Any:
        snapshots.add(options["discovery_id"])
        if not rejected:
            rejected.append(options["selections"][0])
        if rejected[0] in options["selections"]:
            raise ResearchDiscoveryValidationError("research_discovery_candidate_not_ingestable")
        return resolve(**options)

    async def save(**options: Any) -> dict[str, Any]:
        (url,) = options["form_data"].urls
        assert url == "https://fresh.example/2.pdf"
        media_id, _, _ = media_database.add_media_with_keywords(
            title="Paper 2",
            media_type="pdf",
            content="Water quality",
            keywords=[],
            safe_metadata=json.dumps(options["trusted_source_metadata_by_url"][url]),
        )
        return {"results": [{"input_ref": url, "db_id": media_id, "status": "Success"}]}

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kw: paper(int(kw["url"].split("/works/W")[1])))
    monkeypatch.setattr(discovery, "resolve_discovery_selections", reject_first)
    monkeypatch.setattr(discovery, "add_media_persist", save)
    results = await run(media_database, [observation(1), observation(2)])
    assert [row.status for row in results] == ["restricted", "added"]
    assert len(snapshots) == 1 and results[1].version_number == 1


async def test_arxiv_reuse_requires_consistent_known_revision(media_database: Any) -> None:
    """A verified version of the right work is still wrong if its pinned arXiv revision differs."""
    media_id, _, _ = media_database.add_media_with_keywords(
        title="Trial",
        media_type="pdf",
        content="First draft",
        keywords=[],
        safe_metadata=json.dumps({"arxiv_id": "2401.00001", "pdf_url": "https://arxiv.org/pdf/2401.00001v1.pdf"}),
    )
    record = {"provider": "arxiv", "aliases": {"arxiv": "2401.00001"}, "existing_media_id": media_id}
    records = [dict(record, provider_ids={"arxiv_id": f"2401.00001v{i}"}) for i in (3, 1)]
    incorrect, correct = await run(media_database, records, allow_download=False)
    assert incorrect.status == "restricted"
    assert correct.status == "existing" and correct.version_number == 1


async def test_exact_versioned_arxiv_identifier_can_be_reused(media_database: Any) -> None:
    """A versioned ID stored by a prior importer is a match for the same revision."""
    media_id, _, _ = media_database.add_media_with_keywords(
        title="Trial",
        media_type="pdf",
        content="Third draft",
        keywords=[],
        safe_metadata=json.dumps({"arxiv_id": "2401.00001v3"}),
    )
    record = {"provider": "arxiv", "aliases": {"arxiv": "2401.00001"}, "provider_ids": {"arxiv_id": "2401.00001v3"}}
    (outcome,) = await run(media_database, [record], allow_download=False)
    assert (outcome.status, outcome.media_id) == ("existing", media_id)


async def test_doi_lookup_is_case_insensitive_and_exact(media_database: Any) -> None:
    """A DOI prefix must not bind to the wrong record, even when the stored case differs."""
    for suffix in ("pAper", "Paper2"):
        media_id, _, _ = media_database.add_media_with_keywords(
            title=suffix,
            media_type="pdf",
            content=f"Full text {suffix}",
            keywords=[],
            safe_metadata=json.dumps({"doi": f"10.1234/{suffix}"}),
        )
        if suffix == "pAper":
            expected = media_id
    record = {**observation(1), "aliases": {"doi": "10.1234/paper"}}
    (outcome,) = await run(media_database, [record], allow_download=False)
    assert (outcome.status, outcome.media_id) == ("existing", expected)


async def test_provider_egress_denial_does_not_drop_other_papers(
    media_database: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocked provider refresh must preserve reuse of a local sibling."""
    from tldw_Server_API.app.core.exceptions import EgressPolicyError

    def blocked(identifier: str) -> None:
        raise EgressPolicyError("blocked")

    monkeypatch.setattr(OpenAlex, "fetch_radar_work", blocked)
    existing, _, _ = media_database.add_media_with_keywords(
        title="Stored study",
        media_type="pdf",
        content="Full text",
        keywords=[],
        safe_metadata=json.dumps({"doi": "10.1234/p2"}),
    )
    results = await run(media_database, [observation(1), observation(2)])
    assert [(r.status, r.media_id) for r in results] == [("restricted", None), ("existing", existing)]


def add_media(db: Any, metadata: dict[str, Any], content: str = "Full text", **options: Any) -> int:
    """Store a synthetic PDF with only the identifiers under test."""
    media_id, _, _ = db.add_media_with_keywords(
        title="Stored study",
        media_type="pdf",
        content=content,
        keywords=[],
        safe_metadata=json.dumps(metadata),
        **options,
    )
    return media_id


@pytest.fixture
def imports(media_database: Any, session: ResearchSessionsDB, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record downloads and save them under the usual Media deduplication rules."""
    downloads: list[str] = []

    async def save(**options: Any) -> dict[str, Any]:
        (url,) = options["form_data"].urls
        downloads.append(url)
        media_id, _, message = media_database.add_media_with_keywords(
            title="Fresh study",
            media_type="pdf",
            content="Full text",
            url=url,
            keywords=[],
            safe_metadata=json.dumps(options["trusted_source_metadata_by_url"][url]),
        )
        return {"results": [{"status": "Success", "db_id": media_id, "input_ref": url, "db_message": message}]}

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kw: paper(int(kw["url"].split("/works/W")[1])))
    monkeypatch.setattr(discovery, "add_media_persist", save)
    return downloads


@pytest.mark.parametrize("empty", [None, "", "{}"])
async def test_saved_analysis_keeps_the_paper_importable(media_database: Any, empty: str | None) -> None:
    """An analysis adds a version without identifiers, but the document is still the matched one."""
    media_id = add_media(media_database, {"doi": "10.1234/p1"})
    for analysis in ("Summary", "Note"):
        create_document_version(
            media_database, media_id, content="Full text", analysis_content=analysis, safe_metadata=empty
        )
    records = [observation(1), {**observation(1), "existing_media_id": media_id}]
    outcomes = await run(media_database, records, allow_download=False)
    assert [(row.status, row.media_id, row.version_number) for row in outcomes] == [("existing", media_id, 3)] * 2


@pytest.mark.parametrize(
    "versions",
    [
        [("Replacement", None)],
        [("Full text", {"doi": "10.1234/other"})],
        [("Full text", {"doi": "10.1234/other"}), ("Full text", None)],
        [("Full text", {"source": "manual"})],
    ],
)
async def test_replaced_or_relabelled_copy_is_refused(
    media_database: Any, versions: list[tuple[str, dict[str, Any] | None]]
) -> None:
    """Other text or later metadata means the matched identifiers no longer describe the document."""
    media_id = add_media(media_database, {"doi": "10.1234/p1"})
    for content, metadata in versions:
        create_document_version(
            media_database, media_id, content=content, safe_metadata=json.dumps(metadata) if metadata else None
        )
    (outcome,) = await run(media_database, [observation(1)], allow_download=False)
    assert (outcome.status, outcome.media_id, outcome.reason) == ("restricted", None, "media_changed")


async def test_empty_text_does_not_prove_an_unchanged_copy(media_database: Any) -> None:
    """Two PDFs without extracted text can still be different documents."""
    media_id = add_media(media_database, {"doi": "10.1234/p1"}, content="")
    create_document_version(media_database, media_id, content="")
    (outcome,) = await run(media_database, [observation(1)], allow_download=False)
    assert (outcome.status, outcome.reason) == ("restricted", "media_changed")


async def test_saved_analysis_does_not_hide_another_revision(media_database: Any) -> None:
    """The matched version's revision evidence still applies, including its original URL."""
    media_id = add_media(media_database, {"arxiv_id": "2401.00001"}, url="https://arxiv.org/pdf/2401.00001v1")
    create_document_version(media_database, media_id, content="Full text", analysis_content="Summary")
    record = {"provider": "arxiv", "aliases": {"arxiv": "2401.00001"}}
    records = [dict(record, provider_ids={"arxiv_id": f"2401.00001v{i}"}) for i in (3, 1)]
    incorrect, correct = await run(media_database, records, allow_download=False)
    assert incorrect.status == "restricted"
    assert (correct.status, correct.version_number) == ("existing", 2)


async def test_deleted_copy_is_imported_again_only_with_consent(media_database: Any, imports: list[str]) -> None:
    """A receipt for a deleted item asks for consent, then allows a normal import."""
    media_id = add_media(media_database, {"doi": "10.1234/p1"}, content="Earlier text")
    permanently_delete_item(media_database, media_id)
    record = {**observation(1), "existing_media_id": media_id}
    (refused,) = await run(media_database, [record], allow_download=False)
    assert (refused.status, refused.media_id, refused.reason) == ("failed", None, "media_removed")
    assert not imports
    (added,) = await run(media_database, [record])
    assert added.status == "added" and added.version_number == 1
    assert media_database.get_media_by_id(added.media_id)["title"] == "Fresh study"
    assert imports == ["https://fresh.example/1.pdf"]


async def test_deleted_receipt_reuses_another_copy_without_download(media_database: Any, imports: list[str]) -> None:
    """A second saved copy needs neither consent nor the network."""
    media_id = add_media(media_database, {"doi": "10.1234/p1"}, content="Earlier text")
    media_database.mark_as_trash(media_id)
    other = add_media(media_database, {"doi": "10.1234/p1"})
    record = {**observation(1), "existing_media_id": media_id}
    (outcome,) = await run(media_database, [record], allow_download=False)
    assert (outcome.status, outcome.media_id) == ("existing", other)
    assert not imports


async def test_trashed_duplicate_directs_the_reader_to_trash(media_database: Any, imports: list[str]) -> None:
    """Media deduplicates against Trash, and restoring needs a grant that this import does not check."""
    (added,) = await run(media_database, [observation(1)])
    media_database.mark_as_trash(added.media_id)
    imports.clear()
    record = {**observation(1), "existing_media_id": added.media_id}
    for consent in (False, True):
        (outcome,) = await run(media_database, [record], allow_download=consent)
        assert (outcome.status, outcome.media_id, outcome.reason) == ("failed", None, "media_in_trash")
    assert not imports
    (outcome,) = await run(media_database, [observation(1)])
    assert (outcome.status, outcome.reason) == ("failed", "media_in_trash")
    assert media_database.get_media_by_id(added.media_id) is None
    media_database.restore_from_trash(added.media_id)
    (restored,) = await run(media_database, [record], allow_download=False)
    assert (restored.status, restored.media_id) == ("existing", added.media_id)


@pytest.mark.parametrize("trashed", [True, False])
@pytest.mark.parametrize("scope", [{"visibility": "team"}, {"owner_user_id": 43}])
async def test_unreadable_receipt_never_becomes_a_download(
    media_database: Any, imports: list[str], scope: dict[str, Any], trashed: bool
) -> None:
    """Losing access must not look like a deletion, even with consent or after the item is trashed."""
    media_id = add_media(media_database, {"doi": "10.1234/p1"}, **scope)
    if trashed:
        media_database.mark_as_trash(media_id)
    record = {**observation(1), "existing_media_id": media_id}
    for consent in (False, True):
        (outcome,) = await run(media_database, [record], allow_download=consent)
        assert (outcome.status, outcome.media_id, outcome.reason) == ("restricted", None, None)
    assert not imports


async def test_hidden_postgres_receipt_stays_refused() -> None:
    """Row security returns no row for denied and deleted items, so neither may become a download."""
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.Ingestion_Media_Processing.radar_handoff import _removed

    def hidden(backend: BackendType) -> Any:
        return SimpleNamespace(backend_type=backend, client_id="42", get_media_by_id=lambda *args, **kwargs: None)

    assert _removed(hidden(BackendType.SQLITE), 7)
    assert not _removed(hidden(BackendType.POSTGRESQL), 7)


async def test_two_personal_copies_are_explained(media_database: Any) -> None:
    """The reader can resolve a duplicate, but only their own copies may be mentioned."""
    for i in (1, 2):
        add_media(media_database, {"doi": "10.1234/p1"}, content=f"Copy {i}")
        add_media(
            media_database, {"doi": "10.1234/p2"}, content=f"Study {i}", **({"owner_user_id": 43} if i == 2 else {})
        )
    personal, shared = await run(media_database, [observation(1), observation(2)], allow_download=False)
    assert (personal.status, personal.media_id, personal.reason) == ("restricted", None, "multiple_copies")
    assert (shared.status, shared.media_id, shared.reason) == ("restricted", None, None)


@pytest.mark.parametrize("doi", ["10.48550/arXiv.2401.00001", "10.48550/ARXIV.2401.00001"])
async def test_arxiv_doi_identifies_the_preprint(media_database: Any, doi: str) -> None:
    """Media saved with only the arXiv DOI is the same work, also beside a journal DOI."""
    media_id = add_media(media_database, {"doi": doi})
    preprint = {
        "provider": "arxiv",
        "aliases": {"arxiv": "2401.00001"},
        "provider_ids": {"arxiv_id": "2401.00001v3"},
    }
    published = {**observation(1), "aliases": {"arxiv": "2401.00001", "doi": "10.1234/p1", "openalex": "W1"}}
    outcomes = await run(media_database, [preprint, published], allow_download=False)
    assert [(row.status, row.media_id) for row in outcomes] == [("existing", media_id)] * 2


@pytest.mark.parametrize("doi", ["10.48550/arXiv.2401.00002", "10.48550/arXiv.2401.00001v1"])
async def test_contradictory_arxiv_doi_is_refused(media_database: Any, doi: str) -> None:
    """A matching arXiv identifier must not mask a DOI for another preprint or revision."""
    add_media(media_database, {"arxiv_id": "2401.00001", "doi": doi})
    record = {"provider": "arxiv", "aliases": {"arxiv": "2401.00001"}, "provider_ids": {"arxiv_id": "2401.00001v3"}}
    (outcome,) = await run(media_database, [record], allow_download=False)
    assert (outcome.status, outcome.media_id) == ("restricted", None)
