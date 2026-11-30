# ADR-110: Embeddings provider execution goes through the adapter registry

**Status:** Proposed
**Date:** 2026-11-29
**Decision owner:** Repository maintainer
**Related task:** TASK-13950.28
**Related plan:** None; stages are recorded in TASK-13950.28

## Decision

The default embeddings path runs every provider through the `EmbeddingsProviderRegistry` (a `ProviderRegistryBase`) by calling the adapter's async `aembed(request)`. The registry holds an adapter for each implemented provider: openai, huggingface, google, cohere, mlx, onnx and local_api.

HTTP adapters (google, cohere, remote huggingface) call `core.http_client.afetch`, so egress policy applies. Engine adapters (openai, keyless huggingface, onnx, local_api) call `request["run_engine"]`, which the embeddings runtime injects, so `core.LLM_Calls` does not import `core.Embeddings`.

The synchronous `embed` path stays behind `LLM_EMBEDDINGS_ADAPTERS_ENABLED`. Adapters with no synchronous path (cohere, onnx, local_api) set `supports_sync_embed = False` and are skipped there.

Providers that are known but have no execution path (voyage, mistral) and `mlx` on `POST /embeddings` are refused with 400 and a single message. Cache, request batching, circuit breaker, provider fallback and vector validation stay in the endpoint runtime. A malformed reply is validated outside the breaker and counts as a breaker success, as before.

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

Adding a provider means adding one adapter and one registry entry. A provider whose adapter cannot be built answers 503. Registry names are case-insensitive, and a failed adapter initialization is retried after one second. Engine-served providers keep their credential, cache and breaker behavior.
