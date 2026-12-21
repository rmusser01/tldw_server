"""Credential boundaries between RAG judging and answer similarity."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Evaluations import rag_evaluator as rag
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

MODEL = "text-embedding-3-small"
JUDGE = "synthetic-anthropic"
EMBED = "synthetic-vector"
PAIR = {"query": "query", "contexts": ["doc"], "response": "answer", "ground_truth": "different reference"}


@pytest.fixture
def providers(monkeypatch):
    """Record inputs at both embedding entry points and the judge gateway."""
    config = {"embedding_config": {"models": {f"openai:{MODEL}": {"provider": "openai"}}}}
    judge = Mock(return_value="4")
    probe = Mock(return_value=[[1.0, 0.0]])
    batches = AsyncMock(return_value=[[1.0, 0.0], [0.0, 1.0]])
    monkeypatch.setattr(rag, "get_embedding_config", lambda: config)
    monkeypatch.setattr(rag, "analyze", judge)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_blocking", probe)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", batches)
    return SimpleNamespace(config=config, judge=judge, probe=probe, batches=batches)


@pytest.mark.parametrize("via_handle", [False, True])
async def test_direct_resolved_judge_defaults_to_llm_similarity(providers, via_handle):
    handle = SimpleNamespace(provider="anthropic", api_key=JUDGE) if via_handle else None
    evaluator = rag.RAGEvaluator(api_key=JUDGE, credentials_resolved=not via_handle, provider_credentials=handle)
    available = evaluator.embedding_available
    result = await evaluator.evaluate(**PAIR, metrics=["answer_similarity"], api_name="anthropic")
    assert not available
    providers.probe.assert_not_called()
    providers.batches.assert_not_called()
    assert providers.judge.call_args.args[3] == JUDGE
    assert JUDGE not in repr((providers.config, result))


async def test_explicit_embedding_key_stays_separate_from_judge(providers):
    evaluator = rag.RAGEvaluator(api_key=JUDGE, judge_provider="anthropic", embedding_api_key=EMBED)
    assert evaluator.embedding_available
    result = await evaluator.evaluate(**PAIR, metrics=["relevance", "answer_similarity"], api_name="anthropic")
    assert providers.judge.call_args.args[0] == "anthropic"
    assert providers.judge.call_args.args[3] == JUDGE
    assert result["metrics"]["answer_similarity"]["method"] == "embeddings"
    for call in (providers.probe.call_args, providers.batches.call_args):
        assert call.args[1] == "openai"
        assert call.kwargs == {"api_key": EMBED, "cache_scope_sensitive": True}
    for key in (JUDGE, EMBED):
        assert key not in repr((providers.config, result))


async def test_bound_judge_cannot_be_reused_for_another_provider(providers):
    evaluator = rag.RAGEvaluator(api_key=JUDGE, judge_provider="anthropic")
    with pytest.raises(ValueError, match="provider") as caught:
        await evaluator.evaluate(**PAIR, metrics=["relevance"], api_name="openai")
    providers.judge.assert_not_called()
    assert JUDGE not in str(caught.value)


async def test_inherit_only_server_embedding_model_on_cross_provider_call(providers):
    evaluator = rag.RAGEvaluator(api_key=JUDGE)
    await evaluator.evaluate(**PAIR, metrics=["relevance", "answer_similarity"], api_name="anthropic")
    assert providers.judge.call_args.args[3] == JUDGE
    assert providers.batches.call_args.kwargs == {"api_key": None, "cache_scope_sensitive": False}
    assert JUDGE not in repr(providers.config)


@pytest.mark.parametrize("provider", ["openai", "oai"])
async def test_matching_legacy_openai_key_is_request_local(providers, provider, tmp_path):
    providers.config["embedding_config"]["models"].clear()
    service = services.UnifiedEvaluationService(db_path=str(tmp_path / "eval.db"), enable_webhooks=False)
    await service.evaluate_rag(**PAIR, metrics=["relevance", "answer_similarity"], api_name=provider, api_key=EMBED)
    assert providers.judge.call_args.args[3] == EMBED
    assert providers.batches.call_args.kwargs == {"api_key": EMBED, "cache_scope_sensitive": True}
    assert providers.config == {"embedding_config": {"models": {}}}


async def test_direct_missing_embedding_configuration_falls_back_without_key_reuse(providers):
    providers.config["embedding_config"]["models"].clear()
    evaluator = rag.RAGEvaluator(api_key=JUDGE)
    await evaluator.evaluate(**PAIR, metrics=["answer_similarity"], api_name="anthropic")
    providers.batches.assert_not_called()
    assert providers.judge.call_args.args[3] == JUDGE


@pytest.mark.usefixtures("offline_token_encodings")
async def test_rag_endpoint_keeps_resolved_credential_on_judge_only(providers, monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as api
    from tldw_Server_API.app.core.Evaluations import user_rate_limiter
    from tldw_Server_API.app.core.Provider_Credentials import byok_helpers, provider_credential_runtime

    runtime = AsyncMock()
    handle = SimpleNamespace(api_key=JUDGE, app_config={}, provider="anthropic", credentials_resolved=True)
    runtime.resolve.return_value = handle
    monkeypatch.setattr(usage_quota_deps, "llm_quota_refusal", AsyncMock(return_value=None))
    monkeypatch.setattr(byok_helpers, "derive_trusted_credential_scope", lambda *_: (1, [], [], False))
    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", Mock(return_value=runtime))
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", str(tmp_path / "eval.db"))
    limiter = AsyncMock()
    limiter.check_rate_limit.return_value = True, {}
    monkeypatch.setattr(user_rate_limiter, "get_user_rate_limiter_for_user", lambda _: limiter)
    service = services.UnifiedEvaluationService(db_path=str(tmp_path / "eval.db"), enable_webhooks=False)
    monkeypatch.setattr(services, "get_unified_evaluation_service_for_user", lambda _: service)
    result = await api.evaluate_rag(
        api.RAGEvaluationRequest(
            query="query",
            retrieved_contexts=["doc"],
            generated_response="answer",
            ground_truth="reference",
            metrics=["answer_similarity"],
            api_name="anthropic",
            model="judge",
        ),
        http_request=SimpleNamespace(),
        response=None,
        user_id="user-1",
        current_user=SimpleNamespace(id=1, id_str="user-1"),
    )
    providers.probe.assert_not_called()
    providers.batches.assert_not_called()
    assert providers.judge.call_args.kwargs["provider_credentials"] is handle
    runtime.resolve.assert_awaited_once_with("anthropic", model="judge")
    runtime.mark_used.assert_awaited_once_with(handle)
    runtime.close.assert_awaited_once()
    assert JUDGE not in result.model_dump_json()


async def test_probe_without_a_bound_judge_keeps_raw_key_private(providers):
    evaluator = rag.RAGEvaluator(api_key=JUDGE)
    assert evaluator.embedding_available
    assert providers.probe.call_args.kwargs == {"api_key": None, "cache_scope_sensitive": False}


async def test_explicit_openai_embedding_key_cannot_follow_a_different_backend(providers):
    with pytest.raises(ValueError, match="OpenAI") as caught:
        rag.RAGEvaluator(embedding_provider="cohere", embedding_api_key=EMBED)
    assert EMBED not in str(caught.value)
    providers.probe.assert_not_called()


async def test_provider_handle_must_match_the_requested_judge(providers):
    handle = SimpleNamespace(api_key=JUDGE, provider="anthropic")
    evaluator = rag.RAGEvaluator(api_key=JUDGE, provider_credentials=handle)
    with pytest.raises(ValueError, match="provider"):
        await evaluator.evaluate(**PAIR, metrics=["relevance"], api_name="openai")
    providers.judge.assert_not_called()


async def test_disabled_model_uses_judge_even_with_an_embedding_key(providers, monkeypatch):
    monkeypatch.setattr(rag, "is_test_mode", lambda: True)
    evaluator = rag.RAGEvaluator(
        api_key=JUDGE, judge_provider="anthropic", embedding_api_key=EMBED, embedding_model=None
    )
    await evaluator.evaluate(**PAIR, metrics=["answer_similarity"], api_name="anthropic")
    providers.batches.assert_not_called()
    assert providers.judge.call_args.args[3] == JUDGE


@pytest.mark.parametrize("via_service", [True, False])
async def test_separate_judge_origin_does_not_inherit_server_embeddings_or_forward_key(
    providers, tmp_path, via_service
):
    """A bare config override also selects a specific deployment before a runtime resolves it."""
    config = {"openai_api": {"api_url": "https://judge.invalid/v1"}}
    if via_service:
        service = services.UnifiedEvaluationService(db_path=str(tmp_path / "eval.db"), enable_webhooks=False)
        await service.evaluate_rag(
            **PAIR, metrics=["answer_similarity"], api_name="openai", api_key=JUDGE, app_config=config
        )
    else:
        evaluator = rag.RAGEvaluator(api_key=JUDGE, app_config=config)
        await evaluator.evaluate(**PAIR, metrics=["answer_similarity"], api_name="openai")
    providers.batches.assert_not_called()
    assert providers.judge.call_args.args[3] == JUDGE
    assert providers.judge.call_args.kwargs["app_config"] == config
    assert providers.judge.call_args.kwargs["credentials_resolved"] is False
