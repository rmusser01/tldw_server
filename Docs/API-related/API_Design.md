# API Design

## Introduction
This document outlines the current API design for the TL;DW Server (tldw_server).

## Principles
- RESTful JSON over HTTP (OpenAPI 3.0 with FastAPI)
- Streaming where applicable (Chat, Audio)
- Prefer capability toggles via request payloads over endpoint sprawl
- Liberal input acceptance, strict parsing, explicit errors

## Base URLs
- API base path: `/api/v1` (host depends on deployment)
- Local development:
  - OpenAPI docs: `http://127.0.0.1:8000/docs`
  - ReDoc: `http://127.0.0.1:8000/redoc`
  - Quickstart: `http://127.0.0.1:8000/api/v1/config/quickstart`

## Auth Modes
- Single user: header `X-API-KEY: <key>`
- Multi user: `Authorization: Bearer <JWT>` with OAuth2 login

----------------------------------

## Resource Map (Current)
- Authentication & Users
  - `/api/v1/auth/*` (login, refresh, logout, register)
  - `/api/v1/users/*` (profile, password, sessions, storage)
- Chat (OpenAI-compatible)
  - `/api/v1/chat/completions`
  - Conversation metadata: `/api/v1/chat/conversations`, `/api/v1/chat/analytics` (alias: `/api/v1/chats/conversations`)
  - Additional: per-user dictionaries, document generator
- Audio (STT/TTS)
  - `/api/v1/audio/speech` (TTS)
  - `/api/v1/audio/transcriptions`, `/api/v1/audio/translations` (STT)
  - WebSocket: `/api/v1/audio/stream/transcribe`
- Media
  - `/api/v1/media` (ingest/list/update/delete)
  - `/api/v1/media/search` (POST)
  - Rich ingestion/processing sub-operations
- RAG (Unified)
  - `/api/v1/rag/search` (hybrid FTS5 + embeddings + re-ranking)
  - `/api/v1/rag/capabilities`
  - Convenience: `/api/v1/rag/simple` and `/api/v1/rag/advanced`
- Embeddings & Vector Stores (OpenAI-compatible)
  - `/api/v1/embeddings`
  - `/api/v1/vector-stores/*` (indexes, vectors, batches)
- Characters & Chats
  - `/api/v1/characters/*`
  - Character chat sessions/messages under `/api/v1/chats` and related paths
- Prompts & Prompt Studio
  - `/api/v1/prompts/*` (library)
  - Prompt collections: `/api/v1/prompts/collections/*` (user-scoped, DB-backed)
  - Prompt Studio: projects, prompts, tests, optimization, websocket
  - Keywords for prompts: `/api/v1/prompts/keywords/*` (no global `/keywords`)
- Notes
  - `/api/v1/notes/*`
- Evaluations (Unified)
  - `/api/v1/evaluations/*` (OpenAI-compatible shapes + TL;DW-specific)
- LLM Providers & Local LLM
  - `/api/v1/llm/providers`, `/api/v1/llm/models/metadata`
  - Llama.cpp helpers: `/api/v1/llamacpp/*`
- Research & Paper Search
  - `/api/v1/research/websearch`
  - `/api/v1/paper-search/{arxiv|biorxiv|semantic-scholar}`
- Chatbooks (Import/Export)
  - `/api/v1/chatbooks/export`, `/api/v1/chatbooks/import` (+ job/status)
- System, Health & Monitoring
  - `/health`, `/ready`
  - `/metrics` (Prometheus), `/api/v1/metrics` (JSON)
  - MCP Unified, config info, sync, admin

----------------------------------

## Notes and Clarifications
- OpenAI compatibility:
  - Chat: `/api/v1/chat/completions`
  - Embeddings: `/api/v1/embeddings`
  - Audio STT/TTS: `/api/v1/audio/transcriptions`, `/api/v1/audio/speech`
- Keywords:
  - No global `/api/v1/keywords`. Prompt keywords live under `/api/v1/prompts/keywords/*`. Media keywords are provided via media payloads/DB.
- Prompt collections:
  - `/api/v1/prompts/collections/*` is production-backed (user-scoped persistence in Prompts DB), not a test/dev-only in-memory surface.
- Sync send entities:
  - `POST /api/v1/sync/send` only accepts `Media`, `Keywords`, and `MediaKeywords` in change entries. Unsupported entities are rejected with `400`.
- Import/Export:
  - Use Chatbooks: `/api/v1/chatbooks/export` and `/api/v1/chatbooks/import`.
- Tools:
  - The `tools` router is minimal; web/paper search live under `research` and `paper-search`.
- Trash:
  - Soft delete exists in DBs, but a public `/api/v1/trash` surface is not exposed yet.
  - `DELETE /api/v1/media/{media_id}/permanent` returns HTTP 204 when it deletes a trashed item. If a restore makes the item active before deletion, it stays in the library and the request returns HTTP 409. A missing or already deleted item returns HTTP 404.
  - `POST /api/v1/media/trash/empty` counts completed deletions in `deleted_count`. If a restore makes a listed item active before deletion, the response includes its ID in `failed_ids` and increments `failed_count`.
- LLM:
  - Text generation flows through Chat completions. `/api/v1/llm/generate` is not present.

----------------------------------

## Representative Endpoints
- Auth & Users
  - `POST /api/v1/auth/login`, `POST /api/v1/auth/refresh`, `POST /api/v1/auth/logout`
  - `POST /api/v1/auth/register`
  - `GET /api/v1/users/me`, `PUT /api/v1/users/me`
- Chat
  - `POST /api/v1/chat/completions`
  - `GET /api/v1/chat/conversations`, `PATCH /api/v1/chat/conversations/{id}`
  - `GET /api/v1/chat/conversations/{id}/tree`, `GET /api/v1/chat/analytics`
- Media
  - `GET /api/v1/media`, `GET /api/v1/media/{id}`
  - `POST /api/v1/media`, `PUT /api/v1/media/{id}`, `DELETE /api/v1/media/{id}`
  - `POST /api/v1/media/search`
- RAG
  - `POST /api/v1/rag/search`, `GET /api/v1/rag/capabilities`
- Embeddings & Vector Stores
  - `POST /api/v1/embeddings`
  - `POST /api/v1/vector-stores/indexes`, `GET /api/v1/vector-stores/indexes/{id}` (and related)
- Audio
  - `POST /api/v1/audio/speech`, `POST /api/v1/audio/transcriptions`
  - `WS /api/v1/audio/stream/transcribe`
- Prompts & Prompt Studio
  - `GET /api/v1/prompts`, `POST /api/v1/prompts`, `PUT /api/v1/prompts/{id}`, `DELETE /api/v1/prompts/{id}`
  - `POST /api/v1/prompts/search`, `GET /api/v1/prompts/export`, `POST /api/v1/prompts/import`
    - Import, bulk delete and bulk keyword updates run off the event loop with a bounded prompt-batch concurrency limiter (up to 8 concurrent prompt batches per event loop) so concurrent bulk requests cannot starve unrelated routes on the shared FastAPI worker pool. When the prompt-batch limiter is full, requests wait for a slot. Rows run sequentially on one worker connection, which closes when the batch finishes. Keyword lookups use pages of up to 900 IDs. Imports remember up to 900 recent duplicate suffixes. The request and response lists still scale with the number of submitted rows.
    - Duplicate names are checked in the same transaction as each insert. Imports skip occupied names when `skip_duplicates` is true. Otherwise the server tries `duplicate 1 - name`, `duplicate 2 - name` and so on. Stored Trash labels count as occupied. A failed insert does not reserve its name.
    - Bulk import accepts legacy text prompts. Every item needs a nonblank name and either `details` or `content`. An empty `details` string is valid and takes precedence over `content`. The server checks these fields across the batch before saving any rows. Use `POST /api/v1/prompts` to save a structured definition.
  - `GET /api/v1/prompts/{id}/versions`, `POST /api/v1/prompts/{id}/versions/{version}/restore`
    - History lists authored snapshots with their native prompt definition and recorded keywords. Usage updates can leave gaps in version numbers. A restore creates a new version and preserves the current usage count and last-used time.
    - Older snapshots with unknown keyword membership remain readable with `restorable: false`. Restoring one returns HTTP 409. A pruned or usage-only version returns HTTP 404.
  - `POST /api/v1/prompts/collections/create`, `GET /api/v1/prompts/collections/{collection_id}`
  - `POST /api/v1/prompts/templates/variables`, `POST /api/v1/prompts/templates/render`
  - `POST /api/v1/prompts/bulk/delete`, `POST /api/v1/prompts/bulk/keywords`
    Each keyword edit commits its removals and additions together. The response counts successful prompts and lists the IDs that failed.
  - `GET /api/v1/prompts/keywords`, `POST /api/v1/prompts/keywords`
- Sync
  - `POST /api/v1/sync/send`, `GET /api/v1/sync/get`
- Evaluations
  - `POST /api/v1/evaluations`, `GET /api/v1/evaluations/runs`
- LLM Providers & Local LLM
  - `GET /api/v1/llm/providers`, `GET /api/v1/llm/models/metadata`
  - `POST /api/v1/llamacpp/start_server`, `POST /api/v1/llamacpp/stop_server`
- Research & Paper Search
  - `POST /api/v1/research/websearch`
    - With `aggregate=true`, chunk summaries and the final report share one `[Web-Scraping]` `relevance_llm_timeout_s` budget (30 seconds by default) after relevance scoring. If that budget expires or the shared provider pool is full, the response contains ordered evidence and chunk previews with `generated=false`. A disconnect stops further report calls. An in-flight provider keeps its worker slot until it finishes.
  - `GET /api/v1/paper-search/arxiv`, `GET /api/v1/paper-search/biorxiv`, `GET /api/v1/paper-search/semantic-scholar`
- Chatbooks
  - `POST /api/v1/chatbooks/export`, `POST /api/v1/chatbooks/import`
- Health & Monitoring
  - `GET /health`, `GET /ready`, `GET /metrics`, `GET /api/v1/metrics`

----------------------------------

## Links
https://levelup.gitconnected.com/great-api-design-comprehensive-guide-from-basics-to-best-practices-9b4e0b613a44
https://github.com/TypeError/secure
