# ADR-143: Media Library IA, Server-Backed Collections, Ecosystem Route Boundaries, and Multimodal Streaming

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (product decisions 1–6)
**Related task:** TASK-16053
**Related spec/plan:** `IMPLEMENTATION_PLAN_media_ux_remediation.md`

## Decision

Establish `/media` as the canonical multimodal Media Library & Inspector with a consolidated single-header/single-scroller layout and toggleable Right Inspector drawer; unify Media Collections onto the server-backed `/api/v1/media/collections` API (with one-click migration from legacy browser-local collections) while renaming `/collections` in navigation to `"Reading List"` and folding `/items` into `/reading`; remove the `Notes` toggle from `/media` in favor of deep-linked `/notes?note=<id>` handoffs; link PDF/EPUB items directly to `/document-workspace?open=<id>` (preserving ADR-007); introduce authenticated Range-capable media streaming alongside batch reading-progress and server-side collection/favorite filtering contracts; and consolidate `/media-multi` into `/media?view=compare` (retaining `/media-multi` and `/review` as compatibility redirects).

## Context

An independent HCI/UX and backend-to-UI audit of `/media` (`TASK-16053`) identified systemic structural friction across chrome layering, library taxonomy, scale truthfulness, multimodal consumption, cross-route handoffs, and hidden backend capabilities:

- **Chrome layering & scroll trapping:** Five stacked horizontal chrome strips above content (`MediaCollectionManager`, Chapters/Sections rollout checkboxes, standalone `"Create study pack"` row, `MediaKnowledgeActions`, and `ContentViewer` header) plus three-deep nested left-rail scrollers (`Recent imports` `30dvh` -> `max-h-52`, `Find media` `25dvh`, `ResultsList`) consumed 40–58% of reading viewport height.
- **Taxonomy & Collections collision:** Three disconnected systems shared the name `"Collections"` (`/collections` Reading List, `/media` browser-local `media:collections:v1`, and server-backed `/api/v1/media/collections` whose `listMediaCollections()` was never wired into UI). Meanwhile `/media-multi` carried four different labels across navigation registries, `/items` duplicated Reading List while orphaned from nav, `/content-review` (local Quick Ingest drafts) sat under `safety`, and the half-supported `Notes` tab in `/media` showed false `0` badges and six silently ignored filters.
- **Scale & side-effect defects:** Client-side post-pagination filtering broke `j`/`k` and Prev/Next indices and pagination counts; `useMediaSelection.ts` fired up to 100 sequential `/progress` calls per page; expanding Document Intelligence or clicking Annotate fired mutating `POST /insights` and external `GET /references?enrich=true`; editing annotations invoked blocking `window.prompt()`; and audio/video playback buffered up to 64 MiB into browser RAM before playback could start.
- **Unexposed backend depth & broken handoffs:** Embeddings readiness/semantic search (`media_embeddings.py`), structured Claims & FVA verification (`claims.py`), `PATCH /{id}/metadata`, linked Document Chats (`document_chats.py`), annotated PDF export (`document_rendering.py`), and SSE job streaming (`ingest_jobs.py`) were unexposed on `/media`, while `/media` -> `/notes`, `/media-multi` -> `/media-trash`, and `/media-collections/[id]` -> `/knowledge` dropped deep-link context.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep browser-local `media:collections:v1` alongside `/collections` and `/api/v1/media/collections` | Sustains permanent naming collision, page-local client filtering, and invisible server collections after Quick Ingest closes. |
| Build full Notes CRUD/search/bulk parity inside `/media` | Duplicates `/notes` (`ADR-142`) while prolonging ID collisions, ignored filters, and missing permalinks; deep-linking `/notes?note=<id>` preserves clean ownership. |
| Embed `react-pdf`/`epubjs` directly inside `/media` immediately | Duplicates `/document-workspace` bundle weight and conflicts with `ADR-007`'s specialized route boundary; a prominent 1-click `"Open in Document Reader"` CTA resolves the silo immediately while keeping inline preview open as a future data-driven option. |
| Keep `/media-multi` as a permanently separate search/filter/bulk codebase | Sustains ongoing feature drift (asymmetric bulk actions, duplicate filter rails, and `"Generate analysis in Media"` bounce-backs); phased convergence into `/media?view=compare` eliminates duplication while keeping redirects intact. |
| Keep `/items` as a separate top-level navigation surface | Duplicates Reading List's `saved`/`reading`/`read`/`archived` lifecycle and adds redundant library navigation. |

## Consequences

1. **Collections & Reading List Boundary:** Navigation labels `/collections` (`/reading`) as **"Reading List"** (aligned with `ADR-141`). `/media` lists, filters, and manages durable server-backed **Library Collections** via `/api/v1/media/collections`, offering a one-click import for any existing browser-local `media:collections:v1` records. `/items` redirects cleanly to `/reading`.
2. **Media vs Notes Boundary:** `/media` removes the `Notes` list toggle and focuses strictly on Media items, while preserving `"Create note"` (deep-linking `/notes?note=<id>`) and cross-surface note references.
3. **PDF/EPUB Handoff (`ADR-007`):** `/media` surfaces a prominent `"Open in Document Reader"` CTA linking to `/document-workspace?open=<id>` for PDF/EPUB/document items and `"Export annotated PDF"` (`/api/v1/media/{id}/annotated-file`) where applicable.
4. **Media/Multi Consolidation:** Horizon 1 extracts shared filter/bulk controls across `/media` and `/media-multi`; Horizon 2 integrates multi-item comparison/stacked reading as `/media?view=compare`, retaining `/media-multi` and `/review` as compatibility redirects.
5. **Backend Contracts:**
   - `POST /api/v1/media/progress/batch` eliminates the N+1 sequential `/progress` storm.
   - `GET /api/v1/media` and `POST /api/v1/media/search` accept optional `collection_id` and `favorites_only` (backed by server-side media favorites or collection membership) for truthful paginated filtering.
   - `GET /api/v1/media/{media_id}/file` supports HTTP `Range` (`206 Partial Content`, `Accept-Ranges: bytes`) and authenticated short-lived signed stream tokens / cookie transport for >64 MiB audio/video playback, with immediate download fallback.
   - `GET /api/v1/media/ingest/jobs/events/stream` powers live `Recent imports` progress badging without 8s polling.
6. **Inspector IA & Intelligence Hygiene:** `/media` consolidates item actions into one sticky header + toggleable Right Inspector drawer (`Info`, `AI`, `Claims`, `Intel`, `Versions`), lazy-fetches Document Intelligence tabs on demand without side-effecting `POST /insights`, surfaces Embeddings readiness + Semantic search (`media_embeddings.py`) and structured Claims + FVA verification (`claims.py`), and enforces WCAG 2.2 AA contrast and 44px mobile touch targets.

## Follow-up

- `TASK-16053` tracks Horizons 0–2 implementation, backend contract tests, frontend Vitest suites, TypeScript checks, and Bandit security verification.
- Related governing decisions: [ADR-007](007-research-workspace-canonical-first-slice-shell.md), [ADR-008](008-workspace-split-key-persistence-and-indexeddb-offload.md), [ADR-022](022-embeddings-api-and-media-pipeline.md), [ADR-066](066-explicit-web-capture-and-refresh-snapshots.md), [ADR-100](100-document-workspace-chat-association.md), [ADR-103](103-quick-ingest-collection-plan-identity.md), [ADR-141](141-watchlists-cadence-ia-and-ecosystem-boundaries.md), [ADR-142](142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md).
