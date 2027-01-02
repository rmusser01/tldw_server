from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.Research.discovery.models import (
    DiscoveryMetrics,
    DiscoveryOACandidate,
    DiscoveryProvenance,
    DiscoveryResult,
    DiscoverySearchResponse,
    SourceStatus,
)
from tldw_Server_API.app.core.exceptions import (
    ResearchDiscoveryBadRequestError,
    ResearchDiscoveryTimeoutError,
    ResearchDiscoveryUpstreamError,
    ResearchDiscoveryValidationError,
)


pytestmark = pytest.mark.unit


def _client_with_service(service):
    from tldw_Server_API.app.api.v1.endpoints import research_discovery

    app = FastAPI()
    app.include_router(research_discovery.router, prefix="/api/v1/research")
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[research_discovery.get_research_discovery_service] = lambda: service
    return TestClient(app)


@pytest.fixture
def local_discovery_search(tmp_path):
    from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
    from tldw_Server_API.app.core.Research.discovery.adapters import CrossrefDiscoveryAdapter, OpenAlexDiscoveryAdapter
    from tldw_Server_API.app.core.Research.discovery.catalog import default_source_catalog
    from tldw_Server_API.app.core.Research.discovery.oa import ResearchOAResolver
    from tldw_Server_API.app.core.Research.discovery.router import ResearchSourceRouter
    from tldw_Server_API.app.core.Research.discovery.service import ResearchDiscoveryService

    shared = "10.1000/shared"
    alpha = {"title": "Catalog A", "doi": shared, "rank": "1", "pdf_url": "https://openalex.example/paper.pdf"}
    other = {
        "title": "Second in A", "doi": "10.1000/second", "source_rank": 2,
        "pdf_url": "https://openalex.example/second.pdf",
    }
    unranked = {"title": "Unranked in A", "doi": "10.1000/unranked"}
    beta = {"title": "Catalog B", "doi": shared, "source_rank": 1, "pdf_url": "https://crossref.example/paper.pdf"}
    beta_only = {"title": "Provider B result with a longer title", "doi": "10.1000/beta", "rank": 1}
    # Duplicate hits from this provider have one physical candidate identity.
    records_a = [alpha, other, unranked, alpha.copy()]
    records_b = [beta, beta_only]
    catalog = default_source_catalog()
    router = ResearchSourceRouter(
        catalog=catalog,
        adapters={
            "openalex": OpenAlexDiscoveryAdapter(search_fn=lambda *_a, **_kw: (records_a, len(records_a), None)),
            "crossref": CrossrefDiscoveryAdapter(search_fn=lambda *_a, **_kw: (records_b, len(records_b), None)),
        },
    )

    def resolve(doi):
        if doi == shared:
            return "https://repository.example/paper.pdf", None
        return None, "No open copy available"

    db = ResearchSessionsDB(tmp_path / "discovery.db")
    service = ResearchDiscoveryService(
        catalog=catalog, router=router, snapshot_db=db, oa_resolver=ResearchOAResolver(resolve)
    )
    with _client_with_service(service) as client:
        response = client.post(
            "/api/v1/research/discovery/search",
            json={"query": "catalog ranking", "source_ids": ["crossref", "openalex"], "per_source_limit": 8},
        )
        response.raise_for_status()
        payload = response.json()
        snapshot = db.get_discovery_snapshot(payload["discovery_id"], owner_user_id="1")
        assert snapshot.response_json["results"] == payload["results"]  # nosec B101
        yield payload["results"]


def test_mounted_search_and_snapshot_retain_provider_local_ranks(local_discovery_search):
    by_doi = {item["doi"]: item for item in local_discovery_search}
    shared = by_doi["10.1000/shared"]
    assert shared["primary_source_id"] == "openalex"  # nosec B101
    assert "source_rank" not in shared["safe_metadata"]  # nosec B101
    assert [(p["source_id"], p["source_rank"]) for p in shared["merged_provenance"]] == [  # nosec B101
        ("openalex", 1), ("openalex", 1), ("crossref", 1)
    ]
    assert by_doi["10.1000/second"]["merged_provenance"][0]["source_rank"] == 2  # nosec B101
    assert by_doi["10.1000/unranked"]["merged_provenance"][0]["source_rank"] is None  # nosec B101
    assert [item["ranking_signals"]["primary_source_priority"] for item in local_discovery_search] == [  # nosec B101
        10, 10, 10, 30
    ]


def test_mounted_candidate_order_recommendation_and_warnings_survive_snapshot(local_discovery_search):
    by_doi = {item["doi"]: item for item in local_discovery_search}
    shared = by_doi["10.1000/shared"]
    candidates = shared["oa_candidates"]
    assert len({item["candidate_id"] for item in candidates}) == 3  # nosec B101
    assert [item["rank"] for item in candidates] == [1, 2, 3]  # nosec B101
    assert {item["provider"] for item in candidates[:2]} == {"openalex", "crossref"}  # nosec B101
    assert candidates[-1]["provider"] == "unpaywall"  # nosec B101
    assert shared["recommended_candidate_id"] == candidates[0]["candidate_id"]  # nosec B101
    stable, warning = by_doi["10.1000/second"]["oa_candidates"]
    assert (stable["rank"], warning["rank"], warning["safe_url"]) == (1, 2, None)  # nosec B101
    assert by_doi["10.1000/second"]["recommended_candidate_id"] == stable["candidate_id"]  # nosec B101
    warning_result = by_doi["10.1000/unranked"]
    warning, = warning_result["oa_candidates"]
    assert (warning["rank"], warning["provider"], warning["safe_url"]) == (1, "unpaywall", None)  # nosec B101
    assert warning["warnings"] and warning_result["recommended_candidate_id"] is None  # nosec B101


def _discovery_response() -> DiscoverySearchResponse:
    return DiscoverySearchResponse(
        discovery_id="rd_test",
        query="retrieval augmented generation",
        results=(
            DiscoveryResult(
                result_id="result-1",
                fingerprint="fp-1",
                primary_source_id="openalex",
                primary_provider="openalex",
                discovery_mode="api",
                title="Retrieval augmented generation overview",
                authors=("Ada Lovelace",),
                abstract="A paper about retrieval augmented generation.",
                doi="10.1000/rag",
                pmid=None,
                pmcid=None,
                arxiv_id=None,
                provider_ids={"openalex": "W123"},
                canonical_url="https://openalex.org/W123",
                published_at="2024-01-01",
                updated_at=None,
                source_category="open_research_graph",
                oa_candidates=(
                    DiscoveryOACandidate(
                        candidate_id="oa-1",
                        candidate_type="landing_page",
                        safe_url="https://example.test/paper",
                        resolver_reference=None,
                        url_redacted=False,
                        requires_reresolution=False,
                        provider="openalex",
                        access_status="open",
                        license_hint="cc-by",
                        content_type_hint="html",
                        rank=1,
                        confidence=0.9,
                        warnings=(),
                    ),
                ),
                recommended_candidate_id="oa-1",
                ingest_eligible=True,
                dedupe_confidence=1.0,
                ranking_signals={"score": 0.95},
                warnings=(),
                merged_provenance=(
                    DiscoveryProvenance(
                        source_id="openalex",
                        provider="openalex",
                        discovery_mode="api",
                        provider_ids={"openalex": "W123"},
                        url="https://openalex.org/W123",
                        source_rank=1,
                        status="ok",
                        warnings=(),
                        safe_metadata={"source": "test"},
                        adapter_version="test",
                    ),
                ),
                safe_metadata={"topic": "rag"},
                adapter_version="test",
                catalog_version="research-discovery-v1",
            ),
        ),
        source_statuses=(
            SourceStatus(
                source_id="openalex",
                provider="openalex",
                status="ok",
                message=None,
                result_count=1,
                elapsed_ms=12.5,
                warnings=(),
            ),
        ),
        warnings=(),
        effective_config={"source_ids": ["openalex"], "fallback_policy": "disabled"},
        catalog_version="research-discovery-v1",
        metrics=DiscoveryMetrics(
            selected_source_count=1,
            result_count=1,
            deduped_result_count=1,
            oa_candidate_count=1,
            elapsed_ms=20.0,
        ),
    )


def test_sources_returns_default_catalog_openalex_flags():
    from tldw_Server_API.app.api.v1.endpoints import research_discovery

    app = FastAPI()
    app.include_router(research_discovery.router, prefix="/api/v1/research")

    with TestClient(app) as client:
        response = client.get("/api/v1/research/sources")

    assert response.status_code == 200
    payload = response.json()
    assert payload["catalog_version"] == "research-discovery-v1"
    openalex = next(source for source in payload["sources"] if source["source_id"] == "openalex")
    assert openalex["configured"] is True
    assert openalex["fallback_enabled"] is False
    assert openalex["fallback_configurable"] is False
    assert openalex["capabilities"]["searchable"] is True


def test_search_passes_owner_and_request_to_service():
    captured = {}

    class StubService:
        async def search(self, **kwargs):
            captured.update(kwargs)
            return _discovery_response()

    with _client_with_service(StubService()) as client:
        response = client.post(
            "/api/v1/research/discovery/search",
            json={
                "query": " retrieval augmented generation ",
                "source_ids": ["openalex"],
                "categories": ["open_research_graph"],
                "per_source_limit": 3,
                "total_limit": 7,
                "fallback_policy": "disabled",
                "filters": {"year": 2024},
            },
        )

    assert response.status_code == 200
    assert captured == {
        "owner_user_id": "1",
        "query": " retrieval augmented generation ",
        "source_ids": ["openalex"],
        "categories": ["open_research_graph"],
        "per_source_limit": 3,
        "total_limit": 7,
        "fallback_policy": "disabled",
        "filters": {"year": 2024},
    }
    payload = response.json()
    assert payload["discovery_id"] == "rd_test"
    assert payload["results"][0]["title"] == "Retrieval augmented generation overview"
    assert payload["metrics"]["result_count"] == 1


def test_content_router_specs_include_research_discovery():
    from tldw_Server_API.app.api.v1.router_groups.content import iter_content_router_specs

    specs = list(iter_content_router_specs())
    spec = next(item for item in specs if item.name == "research_discovery")

    assert spec.prefix == "/api/v1/research"
    assert spec.route_key == "research"
    assert spec.tags == ("research-discovery",)
    assert spec.resolve_router() is not None


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (ResearchDiscoveryValidationError("source_selection_over_cap:9:8"), 422),
        (ResearchDiscoveryValidationError("research_discovery_fallback_disabled"), 422),
        (ResearchDiscoveryValidationError("research_discovery_no_runnable_sources"), 422),
        (ResearchDiscoveryValidationError("research_discovery_query_contains_unsafe_url"), 422),
        (ResearchDiscoveryValidationError("research_discovery_filters_contain_unsafe_url"), 422),
        (ResearchDiscoveryUpstreamError("research_discovery_all_sources_failed"), 502),
        (ResearchDiscoveryTimeoutError("research_discovery_total_timeout"), 504),
        (ResearchDiscoveryBadRequestError("unknown_source:missing"), 400),
    ],
)
def test_search_maps_service_errors(exc, expected_status):
    class StubService:
        async def search(self, **_kwargs):
            raise exc

    with _client_with_service(StubService()) as client:
        response = client.post(
            "/api/v1/research/discovery/search",
            json={"query": "open access", "source_ids": ["openalex"]},
        )

    assert response.status_code == expected_status
    assert response.json()["detail"] == str(exc)


def test_search_rejects_oversized_filters_before_service():
    class StubService:
        async def search(self, **_kwargs):
            raise AssertionError("service should not be called for invalid filters")

    with _client_with_service(StubService()) as client:
        response = client.post(
            "/api/v1/research/discovery/search",
            json={
                "query": "open access",
                "source_ids": ["openalex"],
                "filters": {f"key_{index}": index for index in range(51)},
            },
        )

    assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filters", "reason"),
    [
        ({str(i): i for i in range(50)}, None),
        ({str(i): i for i in range(51)}, "research_discovery_filters_too_many_keys"),
        ({"x": [[[["v"]]]]}, None),
        ({"x": [[[[["v"]]]]]}, "research_discovery_filters_too_deep"),
        ({"x": "é" * 1364}, None),
        ({"x": "é" * 1364 + "a"}, "research_discovery_filters_too_large"),
        ({"api_key": "s" * 8192}, "research_discovery_filters_too_large"),
    ],
    ids=["keys", "too-many", "depth", "too-deep", "bytes", "too-large", "oversized-before-redaction"],
)
async def test_filter_bounds_match_for_http_and_service(tmp_path, filters, reason):
    from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
    from tldw_Server_API.app.core.Research.discovery.adapters import OpenAlexDiscoveryAdapter
    from tldw_Server_API.app.core.Research.discovery.catalog import default_source_catalog
    from tldw_Server_API.app.core.Research.discovery.router import ResearchSourceRouter
    from tldw_Server_API.app.core.Research.discovery.service import ResearchDiscoveryService

    adapter = OpenAlexDiscoveryAdapter(search_fn=lambda *_a, **_kw: ([], 0, None))
    service = ResearchDiscoveryService(
        router=ResearchSourceRouter(catalog=default_source_catalog(), adapters={"openalex": adapter}),
        snapshot_db=ResearchSessionsDB(tmp_path / "filters.db"),
    )
    request = {"query": "test", "source_ids": ["openalex"], "filters": filters}
    with _client_with_service(service) as client:
        response = client.post("/api/v1/research/discovery/search", json=request)
    if reason:
        assert response.status_code == 422
        assert reason in response.json()["detail"][0]["msg"]
        with pytest.raises(ResearchDiscoveryValidationError, match=reason):
            await service.search(owner_user_id="1", **request)
    else:
        response.raise_for_status()
        direct = await service.search(owner_user_id="1", **request)
        assert response.json()["effective_config"]["filters"] == direct.effective_config["filters"] == filters


def test_internal_request_validation_counts_tuples_and_mappings():
    from types import MappingProxyType

    from tldw_Server_API.app.api.v1.schemas.research_discovery_schemas import ResearchDiscoverySearchRequest

    nested = {"x": (MappingProxyType({str(i): i for i in range(50)}),)}
    with pytest.raises(ValueError, match="research_discovery_filters_too_many_keys"):
        ResearchDiscoverySearchRequest(query="test", filters=nested)
