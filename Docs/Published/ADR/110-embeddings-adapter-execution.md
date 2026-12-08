# ADR-110: Embeddings provider execution goes through the adapter registry

**Status:** Proposed
**Date:** 2026-11-29
**Decision owner:** Repository maintainer
**Related task:** TASK-13950.28
**Related plan:** `Docs/superpowers/plans/2026-11-29-task-13950-28-embeddings-adapters.md`

## Decision

The default embeddings path runs every provider through the `EmbeddingsProviderRegistry` (a `ProviderRegistryBase`) by calling the adapter's async `aembed(request)`. The registry holds an adapter for each implemented provider: openai, huggingface, google, cohere, mlx, onnx and local_api.

HTTP adapters (google, cohere, remote huggingface) call `core.http_client.afetch`, so egress policy applies. Engine adapters (openai, keyless huggingface, onnx, local_api) call `request["run_engine"]`, which the embeddings runtime injects, so `core.LLM_Calls` does not import `core.Embeddings`.

On the embeddings endpoint the synchronous `embed` path runs only behind `LLM_EMBEDDINGS_ADAPTERS_ENABLED`. Adapters with no synchronous path (cohere, onnx, local_api) set `supports_sync_embed = False` and are skipped there. Notes semantic indexing (`core/Notes_Graph/semantic_embeddings.py`) calls `embed` directly, with no flag; that caller is outside this decision, but every adapter's `embed` posts through `http_client.fetch`, so the egress policy applies there too (TASK-13950.220).

Providers that are known but have no execution path (voyage, mistral) and `mlx` on `POST /embeddings` are refused with 400 and a single message. Cache, request batching, circuit breaker, provider fallback and vector validation stay in `core/Embeddings/provider_runtime.py`. A malformed reply is validated outside the breaker and counts as a breaker success, as before.

Exactly one function is named `create_embeddings_batch_async`. The layers beneath it are `run_embeddings_batch` (engine) and `submit_texts` (batcher).

This replaces the clause of [ADR-022](022-embeddings-api-and-media-pipeline.md) that makes adapter-registry routing optional with a legacy provider-config fallback. ADR-022's cache, batching, circuit-breaker and fallback rules stay in force.

Direct callers of the synchronous engine (`ChromaDB_Library`, RAG, evaluations, moderation, workflows) and of `AsyncEmbeddingService` are outside this decision.

## Context

Provider execution was split between registry adapters used only behind a flag and per-provider branches inside the endpoint. A provider added to one path was missing from the other, and unimplemented providers answered 501 or ran another provider's code.

## Alternatives considered

| Option | Reason |
| --- | --- |
| Keep the endpoint branches and add adapters beside them | Two execution paths keep diverging. |
| Route the default path through the synchronous `embed` | It drops egress checks, the 429/401 mapping and the circuit breaker. |
| Import the engine from `core.LLM_Calls` | It adds a dependency from adapters to the embeddings package. |

## Consequences

A new provider needs:

1. An adapter in `core/LLM_Calls/providers/` that implements `EmbeddingsProvider.aembed` (an HTTP provider calls `core.http_client.afetch`; an engine provider mixes in `EngineEmbeddingsMixin` and gets a branch in `core/Embeddings/engine_execution.run_engine_embeddings`). It implements `embed` too, or sets `supports_sync_embed = False`.
2. Its entry in `embeddings_adapter_registry.DEFAULT_ADAPTERS`.
3. A value in the `EmbeddingProvider` enum (`core/Embeddings/provider_runtime.py`); without it the request is a 400 "Unknown provider".
4. Its name in `KNOWN_EMBEDDING_PROVIDERS` (`core/Embeddings/embedding_policy.py`) and `IMPLEMENTED_PROVIDERS` (`core/Embeddings/request_policy.py`).
5. A branch in `build_provider_config` (`core/Embeddings/provider_runtime.py`).
6. If it takes a key: `EMBEDDINGS_PROVIDERS_REQUIRE_KEY` (`core/Embeddings/request_execution.py`), and `DEFAULT_BYOK_ALLOWED_PROVIDERS` (`core/Provider_Credentials/byok_helpers.py`) if users may bring their own.
7. Its models in the endpoint's `PROVIDER_MODELS`, for the model listing.

`test_every_known_provider_is_registered_or_refused` fails until step 2 and `KNOWN_EMBEDDING_PROVIDERS` agree.

A provider whose adapter cannot be built answers 503. Registry names are case-insensitive, and a failed adapter initialization is retried after one second. Engine-served providers keep their credential, cache and breaker behavior.
