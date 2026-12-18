"""TASK-13950.222/.221 (R4): agentic paragraph scoring embeds through the runtime's blocking function.

The toolbox embeds in ``_tool_worker`` threads, so it calls ``create_embeddings_batch_blocking`` with the provider and
model from its config and the key, endpoint or handle resolved in the async frame. A refusal disables provider
embeddings for the request and records its code. No test reaches a provider.
"""

from __future__ import annotations

import asyncio

import pytest

from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
)
from tldw_Server_API.app.core.RAG.rag_service import agentic_execution
from tldw_Server_API.app.core.RAG.rag_service.agentic_execution import AgenticConfig, AgenticToolbox
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    DENIED_MODEL,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    issue,
    provider_503,
    record_runtime_calls,
)

pytestmark = pytest.mark.unit

THREAD = "embeddings-sync-loop"
HF_ID = f"huggingface:{DENIED_MODEL}"
OPENAI_ID = "openai:text-embedding-3-small"
LOCAL_ID = "local_api:nomic-embed-text"
LOCAL_URL = "http://local-embeddings.example/v1"


def _config(model_id: str, **spec: str) -> dict:
    provider, model = model_id.split(":", 1)
    return {
        "embedding_config": {
            "default_model_id": model_id,
            "models": {model_id: {"provider": provider, "model_name_or_path": model, **spec}},
        }
    }


def _toolbox(model_id: str, config: dict, call_kwargs: dict | None = None) -> tuple[AgenticToolbox, dict]:
    stage_metadata: dict = {}
    agentic_execution._INTRA_DOC_VEC_CACHE.clear()
    cfg = AgenticConfig(
        enable_metrics=False,
        agentic_use_provider_embeddings_within=True,
        agentic_provider_embedding_model_id=model_id,
    )
    doc = Document(id="agentic-doc", content="alpha paragraph\n\nbeta paragraph", source=DataSource.MEDIA_DB, metadata={})
    toolbox = AgenticToolbox(
        [doc],
        cfg,
        query="alpha",
        embedding_app_config=config,
        embedding_call_kwargs=call_kwargs,
        stage_metadata=stage_metadata,
    )
    return toolbox, stage_metadata


def _shape(call: dict) -> tuple:
    return (call["provider"], call["model_id"], call["api_key"], call["api_url"], call["cache_scope_sensitive"])


# ---- paragraph scoring reaches the batch function ----------------------------------------


def test_agentic_reaches_the_batch_function_with_the_handle(monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    handle = asyncio.run(issue("openai"))  # resolved in the async frame, carried to the worker

    toolbox, _ = _toolbox(OPENAI_ID, _config(OPENAI_ID), {PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: handle})

    assert toolbox.provider_embeddings_allowed and toolbox.provider_embedding_used
    (call,) = runtime_calls
    assert call["texts"] == ["alpha", "alpha paragraph", "beta paragraph"]
    assert call["thread"] == THREAD
    assert call["credentials"] is handle
    assert _shape(call) == ("openai", OPENAI_ID, None, None, False)


def test_agentic_local_api_passes_the_unscrubbed_key_and_url(monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    # A scoped snapshot has the secret scrubbed; the async frame resolved the deployment's key and endpoint.
    snapshot = _config(LOCAL_ID, api_url=LOCAL_URL)
    call_kwargs = {"api_key_override": "local-key", "base_url_override": LOCAL_URL, "credentials_resolved": True}

    toolbox, _ = _toolbox(LOCAL_ID, snapshot, call_kwargs)

    assert toolbox.provider_embedding_used
    (call,) = runtime_calls
    assert call["credentials"] is None
    assert _shape(call) == ("local_api", LOCAL_ID, "local-key", LOCAL_URL, True)


def test_agentic_degrades_on_a_provider_503_as_before(monkeypatch):
    provider_503(monkeypatch)

    toolbox, stage_metadata = _toolbox(HF_ID, _config(HF_ID))

    assert toolbox.provider_embeddings_allowed is False
    assert stage_metadata["failure_code"] == "provider_unavailable"


# ---- a denial disables provider embeddings and records its code --------------------------


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_agentic_denial_disables_provider_embeddings_and_records_the_code(case):
    deny(case)

    toolbox, stage_metadata = _toolbox(HF_ID, _config(HF_ID))

    assert toolbox.provider_embeddings_allowed is False
    assert stage_metadata == {"embedding_coverage": "degraded", "failure_code": case}


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_agentic_warm_vectors_do_not_skip_the_current_policy(case, monkeypatch):
    monkeypatch.setattr(agentic_execution, "_INTRA_DOC_VEC_CACHE", {})
    runtime_calls = record_runtime_calls(monkeypatch)
    config = _config(HF_ID)
    first, _ = _toolbox(HF_ID, config)
    assert first.provider_embedding_used
    assert len(agentic_execution._INTRA_DOC_VEC_CACHE) == 1

    deny(case)
    stage_metadata = {}
    warm = AgenticToolbox(
        first.docs, first.cfg, query=first.query, embedding_app_config=config, stage_metadata=stage_metadata
    )

    assert not warm.provider_embeddings_allowed
    assert stage_metadata == {"embedding_coverage": "degraded", "failure_code": case}
    assert len(runtime_calls) == 1


@pytest.mark.usefixtures("engine_must_not_run")
def test_agentic_request_refusal_records_the_runtime_code():
    # A configured model whose provider the runtime does not know: refused with a 400 before any provider call.
    toolbox, stage_metadata = _toolbox("voyage-x:m", _config("voyage-x:m"))

    assert toolbox.provider_embeddings_allowed is False
    assert stage_metadata == {"embedding_coverage": "degraded", "failure_code": "provider_request_invalid"}
