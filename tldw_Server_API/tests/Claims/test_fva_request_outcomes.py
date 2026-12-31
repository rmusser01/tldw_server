"""Request configuration and ordered outcomes for the mounted FVA verification routes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import claims
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Claims_Extraction import claims_engine, fva_pipeline
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers

_URL = "/api/v1/claims/verify/fva"
_SETTINGS = {
    "FVA_ENABLED": False,
    "FVA_CONFIDENCE_THRESHOLD": 0.85,
    "FVA_CONTESTED_THRESHOLD": 0.32,
    "FVA_MAX_CONCURRENT": 2,
    "FVA_TIMEOUT_SECONDS": 13,
    "FVA_FORCE_CLAIM_TYPES": "general, statistic",
    "FVA_MAX_BUDGET_RATIO": 0.17,
    "FVA_MIN_CONFIDENCE_FOR_SKIP": 0.95,
}


@pytest.fixture
async def fva_requests(monkeypatch):
    """Exercise real routing, batch execution and serialization with local evidence sources."""
    for key in _SETTINGS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, "settings", _SETTINGS.copy())
    retriever = MagicMock()
    retriever.__enter__.return_value = retriever
    retriever.retrieve = AsyncMock(return_value=[])
    monkeypatch.setattr(database_retrievers, "MultiDatabaseRetriever", lambda *args, **kwargs: retriever)
    monkeypatch.setattr(claims_engine, "_claims_local_nli_enabled", lambda: False)
    counterevidence = AsyncMock(return_value=[])
    monkeypatch.setattr(fva_pipeline.AntiContextRetriever, "retrieve_anti_context", counterevidence)
    observed = []
    failures = set()
    process = fva_pipeline.FVAPipeline.process_batch

    async def observe(self, **kwargs):
        observed.append(self.config)
        return await process(self, **kwargs)

    async def verify(self, *, claim, **kwargs):
        if claim.span and claim.span[0] in failures:
            raise RuntimeError("private verifier details")
        return claims_engine.ClaimVerification(claim=claim, confidence=0.1)

    monkeypatch.setattr(fva_pipeline.FVAPipeline, "process_batch", observe)
    monkeypatch.setattr(claims_engine.HybridClaimVerifier, "verify", verify)
    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    app.dependency_overrides[claims.get_auth_principal] = lambda: object()
    app.dependency_overrides[claims.get_request_user] = lambda: SimpleNamespace(id=7)
    app.dependency_overrides[claims.get_media_db_for_user] = lambda: object()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, observed, counterevidence, failures


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [None, {}, {"timeout_seconds": 6}, {"enabled": True, "force_claim_types": []}])
async def test_only_explicit_request_fields_override_fva_settings(fva_requests, override):
    client, observed, counterevidence, _ = fva_requests
    defaults = (await client.get(f"{_URL}/settings")).json()
    body = {"query": "topic", "claims": [{"text": "Repeated claim."}]}
    if override is not None:
        body["fva_config"] = override
    response = await client.post(_URL, json=body)
    assert response.status_code == 200, response.text
    [active] = observed
    expected = {**defaults, **(override or {})}
    assert active.enabled is expected["enabled"]
    assert active.confidence_threshold == expected["confidence_threshold"]
    assert active.contested_threshold == expected["contested_threshold"]
    assert active.max_concurrent_falsifications == expected["max_concurrent_falsifications"]
    assert active.falsification_timeout_seconds == expected["timeout_seconds"]
    assert active.force_falsification_claim_types == expected["force_claim_types"]
    assert active.max_budget_ratio_for_fva == expected["max_budget_ratio"]
    assert active.min_confidence_for_skip == expected["min_confidence_for_skip"]
    assert counterevidence.await_count == int(expected["enabled"])


@pytest.mark.asyncio
async def test_file_settings_reach_verification_without_in_memory_overrides(fva_requests, tmp_path, monkeypatch):
    client, observed, counterevidence, _ = fva_requests
    path = tmp_path / "config.txt"
    path.write_text("[Claims]\nFVA_ENABLED=false\nFVA_TIMEOUT_SECONDS=19\n", encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(path))
    monkeypatch.setattr(config, "_CONFIG_PARSER_CACHE", None)
    monkeypatch.setattr(config, "_CONFIG_SOURCE_METADATA", {})
    monkeypatch.setattr(config, "settings", {})
    defaults = (await client.get(f"{_URL}/settings")).json()
    assert defaults["enabled"] is False
    assert defaults["timeout_seconds"] == 19
    response = await client.post(_URL, json={"query": "topic", "claims": [{"text": "Test."}]})
    assert response.status_code == 200, response.text
    assert observed == [fva_pipeline.FVAConfig(enabled=False, falsification_timeout_seconds=19)]
    counterevidence.assert_not_awaited()


def test_factory_uses_environment_then_explicit_overrides(monkeypatch):
    monkeypatch.setattr(config, "settings", _SETTINGS.copy())
    monkeypatch.setenv("FVA_ENABLED", "true")
    monkeypatch.setenv("FVA_TIMEOUT_SECONDS", "42")
    monkeypatch.setenv("FVA_MAX_CONCURRENT", "0")
    pipeline = fva_pipeline.create_fva_pipeline_from_settings(
        MagicMock(), MagicMock(), config_overrides={"enabled": False}
    )
    assert fva_pipeline.get_fva_config_from_settings().enabled is True
    assert pipeline.config.enabled is False
    assert pipeline.config.falsification_timeout_seconds == 42
    assert pipeline.config.max_concurrent_falsifications == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [{0}, {1}, {0, 1}])
async def test_batch_identifies_failed_occurrences_of_duplicate_text(fva_requests, failed):
    client, _, counterevidence, failures = fva_requests
    failures.update(failed)
    items = [{"text": "Repeated.", "span_start": i, "span_end": i + 1} for i in range(2)]
    response = await client.post(_URL, json={"query": "topic", "claims": items, "fva_config": {"enabled": True}})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["total_claims"] == len(payload["results"]) == 2
    assert payload["falsification_triggered_count"] == counterevidence.await_count == 2 - len(failed)
    assert payload["status_changes"] == {}
    for index, outcome in enumerate(payload["results"]):
        if index in failed:
            assert outcome == {"input_index": index, "claim_text": "Repeated.", "error": "verification_failed"}
        else:
            assert outcome["claim_text"] == "Repeated."
            assert outcome["final_status"] == "unverified"
            assert outcome["falsification_triggered"] is True


@pytest.mark.asyncio
async def test_empty_batch_and_child_cancellation_remain_distinct(monkeypatch):
    pipeline = fva_pipeline.FVAPipeline(MagicMock(), MagicMock())
    empty = await pipeline.process_batch(claims=[], query="topic", documents=[])
    assert empty.results == []
    assert empty.total_claims == empty.falsification_triggered_count == 0
    monkeypatch.setattr(pipeline, "process_claim", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await pipeline.process_batch(claims=[claims_engine.Claim(id="1", text="Test.")], query="topic", documents=[])


def test_null_settings_fall_back_and_blank_env_clears_force_claim_types(monkeypatch):
    from tldw_Server_API.app.core.config_sections.claims import load_fva_settings

    for key in _SETTINGS:
        monkeypatch.delenv(key, raising=False)
    resolved = load_fva_settings(
        {"FVA_TIMEOUT_SECONDS": None, "FVA_FORCE_CLAIM_TYPES": "general, statistic"},
        {"fva_timeout_seconds": "19"},
    )
    assert resolved["falsification_timeout_seconds"] == 19.0
    assert resolved["force_falsification_claim_types"] == ["general", "statistic"]

    monkeypatch.setenv("FVA_FORCE_CLAIM_TYPES", "")
    cleared = load_fva_settings({"FVA_FORCE_CLAIM_TYPES": "general, statistic"}, {})
    assert cleared["force_falsification_claim_types"] == []


@pytest.mark.asyncio
async def test_explicit_null_force_claim_types_preserves_deployment_default(fva_requests):
    client, observed, _, _ = fva_requests
    response = await client.post(
        _URL,
        json={
            "query": "topic",
            "claims": [{"text": "Repeated claim."}],
            "fva_config": {"force_claim_types": None},
        },
    )
    assert response.status_code == 200, response.text
    assert observed[-1].force_falsification_claim_types == ["general", "statistic"]
