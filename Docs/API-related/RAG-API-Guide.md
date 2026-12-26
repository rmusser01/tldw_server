# RAG API Consumer Guide

This guide shows client-facing examples for the active unified RAG API. For a compact endpoint list, see [RAG_API_Documentation.md](RAG_API_Documentation.md). For implementation internals, see [RAG-Developer-Guide.md](../Code_Documentation/RAG-Developer-Guide.md).

## Base URL

```text
http://localhost:8000/api/v1/rag
```

## Authentication

Single-user deployments use:

```http
X-API-KEY: your-api-key
```

Multi-user deployments use:

```http
Authorization: Bearer <JWT>
```

All JSON examples below also require:

```http
Content-Type: application/json
```

## Available RAG Routes

- `POST /ablate`
- `POST /search`
- `POST /search/stream`
- `POST /batch`
- `POST /batch/resume/{checkpoint_id}`
- `GET /simple`
- `GET /advanced`
- `GET /capabilities`
- `GET /vlm/backends`
- `GET /features`
- `POST /feedback/implicit`
- `GET /health/simple`
- `GET /health`
- `GET /health/live`
- `GET /health/ready`
- `GET /cache/stats`
- `POST /cache/clear`
- `GET /cache/warm`
- `GET /metrics/summary`
- `GET /costs/summary`
- `GET /batch/jobs`
- `POST /quality-gate`
- `POST /baseline/save`
- `GET /regression/check`
- `POST /regression/check`

## Implicit feedback

When enabled, `POST /feedback/implicit` returns `{"ok": true}` after the per-user
personalization update is saved. When disabled, the response also includes
`"disabled": true` and no event is saved. Optional analytics runs independently.

HTTP 503 means the event could not be saved. Wait for the `Retry-After`
interval before retrying. Persistent failures can indicate an unreadable or
malformed `rag_personalization.json`. The service leaves damaged history in
place so an operator can restore it from a backup. Each user keeps the most
recent 200 events with up to 50 chunk IDs and 50 impression IDs per event.
Aggregate counts and document preferences outlive that window.

Events are always saved for the signed-in user, and `apply_feedback_boost` always
reads the signed-in user's feedback. A `user_id` in the event, or a
`feedback_user_id` in a search or batch request, is accepted and ignored. A
resumed batch uses the feedback of the user who started it, or of the
administrator who resumes it when an older checkpoint records no owner.

## Core Request Options

`POST /search` accepts `UnifiedRAGRequest`.

Common fields:

```typescript
type SearchMode = "fts" | "vector" | "hybrid";
type PublicSource = "media_db" | "notes" | "characters" | "chats" | "kanban" | "sql";

interface UnifiedSearchRequest {
  query: string;
  sources?: PublicSource[];
  search_mode?: SearchMode;
  top_k?: number;
  min_score?: number;
  keyword_filter?: string[];
  expand_query?: boolean;
  enable_reranking?: boolean;
  reranking_strategy?: "flashrank" | "cross_encoder" | "hybrid" | "llama_cpp" | "llm_scoring" | "two_tier" | "none";
  enable_citations?: boolean;
  enable_generation?: boolean;
  strategy?: "standard" | "agentic";
  session_id?: string;
}
```

## Basic Search

```bash
curl -X POST http://localhost:8000/api/v1/rag/search \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "machine learning concepts",
    "sources": ["media_db"],
    "search_mode": "hybrid",
    "top_k": 5
  }'
```

## Search With Generated Answer

```bash
curl -X POST http://localhost:8000/api/v1/rag/search \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do transformer models use attention?",
    "sources": ["media_db", "notes"],
    "search_mode": "hybrid",
    "enable_generation": true,
    "enable_citations": true,
    "top_k": 10
  }'
```

### Saved conversation citations

`GET /api/v1/chat/conversations/{conversation_id}/citations` returns the saved
bibliography for the entire active conversation. The response includes
`conversation_id`, `citations` and `total_count`. Each document keeps its
first recorded fields, `first_cited_at` and the ordered list of distinct
`message_ids` that cited it. Deleted messages are excluded.

An empty bibliography has a count of zero. A missing or deleted conversation
returns HTTP 404. A failed citation read returns HTTP 500 so clients can retry
without replacing a previously saved bibliography with an empty one.

### Evidence and OCR confidence

With `require_hard_citations`, the service reports the number of supported
answer sentences and their share of the examined sentences in
`metadata.hard_citations`. Each citation identifies a returned document and a
half-open character range. Slicing its content from `start` to `end` gives the
exact evidence. Numeric citation annotations such as `[1]` and `[1][3]` at a
sentence boundary are excluded from the source-text match. A standalone
annotation does not count as a sentence. A verified claim can cite a
paraphrase's source passage when the verifier identifies that passage. The standard pipeline checks the final
candidate after any answer repair. A contrary or neutral source cannot
supply supporting evidence. Quotes require a complete literal match.

For answers over 10,000 characters, the service examines the head and tail and
sets `truncated` to true. When coverage is incomplete or text was omitted, `low_confidence_behavior="ask"` appends a request
for clarification. The `decline` setting replaces the answer with an
insufficient-evidence message.

`ocr_confidence_threshold` filters documents before generation. The first
finite numeric score from `metadata.ocr_confidence` or the legacy
`metadata.ocr.confidence` is compared with the threshold. Zero is a valid
score. Scores equal to the threshold and documents with unknown confidence
remain eligible.

## Agentic Strategy

Agentic mode is selected through the unified search route.

```bash
curl -X POST http://localhost:8000/api/v1/rag/search \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compare the competing explanations in my saved material",
    "sources": ["media_db", "notes"],
    "strategy": "agentic",
    "enable_generation": true,
    "agentic_top_k_docs": 5,
    "agentic_quote_spans": true
  }'
```

When all selected sources complete successfully and find no matches, agentic search returns HTTP 200 with empty document and citation lists and `generated_answer: null`. If retrieval fails and leaves no usable evidence, `POST /search` returns HTTP 503 with `detail.error_code` set to `document_retrieval_failed`. If another selected source supplies evidence, the response keeps those documents and identifies failed sources in `metadata.source_status`.

## Streaming Answers

With `strict_extractive`, the server selects sentences directly from the retrieved
sources. With `require_hard_citations`, it checks the entire answer against the
returned sources before sending any answer text. A verified answer arrives as
a `hard_citations` event with sentence offsets followed by one `delta`. Missing
evidence, incomplete coverage or an answer longer than the 10,000-character
verification window produces a terminal `insufficient_evidence` error without
answer text. Retrieval and provider failures can also end the stream with an
error. Respect `allow_non_stream_fallback` before retrying.

`POST /search/stream` streams NDJSON and requires `enable_generation: true`.

```javascript
const response = await fetch("http://localhost:8000/api/v1/rag/search/stream", {
  method: "POST",
  headers: {
    "X-API-KEY": "your-api-key",
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    query: "Explain retrieval augmented generation",
    sources: ["media_db"],
    search_mode: "hybrid",
    enable_generation: true
  })
});

const reader = response.body.getReader();
const decoder = new TextDecoder();
let buffer = "";

while (true) {
  const { done, value } = await reader.read();
  if (done) break;

  buffer += decoder.decode(value, { stream: true });
  let newlineIndex;
  while ((newlineIndex = buffer.indexOf("\n")) >= 0) {
    const line = buffer.slice(0, newlineIndex);
    buffer = buffer.slice(newlineIndex + 1);
    if (!line.trim()) continue;

    const event = JSON.parse(line);
    if (event.type === "delta") {
      process.stdout.write(event.text);
    }
  }
}
```

## Batch Search

```bash
curl -X POST http://localhost:8000/api/v1/rag/batch \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": [
      "What is RAG?",
      "Explain vector search",
      "When should I use FTS?"
    ],
    "sources": ["media_db"],
    "search_mode": "hybrid",
    "max_concurrent": 5,
    "enable_checkpoint": true
  }'
```

`include_media_ids`, `include_note_ids` and `collection_id` limit every query in the batch, as they do for `/search`. An unknown collection, or one that belongs to another user, returns `404` before any query runs. A resumed batch keeps the items it was started with. A `user_id` in the body is ignored: a batch retrieves as the signed-in user. A resumed batch retrieves as the user who started it, or as the administrator who resumes it when an older checkpoint records no owner.

Resume a checkpointed batch:

```bash
curl -X POST http://localhost:8000/api/v1/rag/batch/resume/checkpoint-id \
  -H "X-API-KEY: your-api-key"
```

## Convenience Search

Simple:

```bash
curl -G http://localhost:8000/api/v1/rag/simple \
  -H "X-API-KEY: your-api-key" \
  --data-urlencode "query=machine learning" \
  --data-urlencode "top_k=5"
```

Advanced:

```bash
curl -G http://localhost:8000/api/v1/rag/advanced \
  -H "X-API-KEY: your-api-key" \
  --data-urlencode "query=quantum computing notes" \
  --data-urlencode "with_citations=true" \
  --data-urlencode "with_answer=true"
```

## Capabilities

Use runtime discovery rather than hard-coding optional feature support:

```bash
curl http://localhost:8000/api/v1/rag/capabilities \
  -H "X-API-KEY: your-api-key"
```

Related discovery endpoints:

```bash
curl http://localhost:8000/api/v1/rag/features \
  -H "X-API-KEY: your-api-key"

curl http://localhost:8000/api/v1/rag/vlm/backends \
  -H "X-API-KEY: your-api-key"
```

## Operational Checks

```bash
curl http://localhost:8000/api/v1/rag/health/live \
  -H "X-API-KEY: your-api-key"

curl http://localhost:8000/api/v1/rag/health/ready \
  -H "X-API-KEY: your-api-key"

curl http://localhost:8000/api/v1/rag/cache/stats \
  -H "X-API-KEY: your-api-key"
```

## Response Shape

`UnifiedRAGResponse` commonly includes:

```json
{
  "documents": [
    {
      "id": "doc_123",
      "content": "Matched content...",
      "metadata": {"title": "Example"},
      "score": 0.92
    }
  ],
  "query": "machine learning concepts",
  "expanded_queries": [],
  "metadata": {"sources_searched": ["media_db"]},
  "timings": {"total": 0.25},
  "generated_answer": "Optional generated answer",
  "citations": []
}
```

With `enable_research_loop`, read `metadata.research.terminal_reason` to see why planning stopped. A planner decision to finish returns `done`. Reaching the configured step limit returns `iteration_limit`. Both set `completed` to true. A provider error, timeout, empty reply, invalid decision or moderation refusal sets `completed` to false and returns `provider_unavailable`, `planner_timeout`, `empty_response`, `invalid_response` or `llm_policy_refused` respectively. Earlier successful steps keep their evidence. When research progress is enabled, the final `research_complete` event carries the same status and completed step count.

Image and video searches use the research planner’s selected provider and model to reformulate queries. Repeating the same media search within a run reuses its results.

## Client Tips

- Prefer `POST /search` for most use cases.
- Use `search_mode: "hybrid"` unless you explicitly need exact text matching or vector-only behavior. Vector behavior is source-dependent; sources without vector indexing use their source-specific retrieval path.
- Use `strategy: "agentic"` through `POST /search` when you need the agentic retrieval strategy.
- Use `POST /search/stream` for generated answers that should render incrementally.
- Call `/capabilities` at startup if your client exposes optional controls.
