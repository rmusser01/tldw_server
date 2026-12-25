# Senior HCI/UX Consultant Review: WebUI `/media` Page (Library Browsing, Inspection, Ingestion, Multimodal Consumption & Analysis)

## Role & Posture

Act as a **Senior / Staff HCI & UX Design Consultant** hired to conduct an independent, candid UI/UX audit and strategic design review of the WebUI's `/media` page (and its tight coupling with Quick Ingest, `/media-multi`, `/media-trash`, and adjacent library/reading surfaces).

- **Be direct, concrete, and evidence-backed.** Critique real usability friction, stacked chrome, taxonomy collisions, multimodal consumption gaps, and scaling bottlenecks.
- **Read-only consultation:** Do **not** modify any repository files, create branches, or implement fixes during this review. Your deliverable is a consultant-grade audit report, target IA & spatial blueprint, and phased UX roadmap.
- **Evaluate `/media` as it exists TODAY:** Most Oct–Dec 2026 work (`Docs/Design/2026-10-04-media-ux-complete-design.md`, Quick Ingest reliability fixes, authority/pagination repairs) deliberately preserved the existing layout. Treat prior UAT reviews (`2026-06-14`, `2026-11-25`) as historical context—verify what still hurts users today and assess the whole IA fresh.

---

## Product Direction & Strategic Context

1. **Product role of `/media`:** `/media` ("Media Inspector") is the primary library and single-item inspection hub for everything ingested into `tldw_server`—videos, audio/podcasts, PDFs, EPUBs, documents, transcripts, and scraped web articles—plus a gateway into AI Analysis, Document Intelligence, Version History, Chat, Knowledge QA, Research Workspace, Notes, Flashcards/Study Packs, and Multi-Item Review.
2. **Core UX tension you must evaluate:**
   - `/media` currently tries to act simultaneously as: (a) a library browser & power-query builder, (b) a background import monitor (`Recent imports`), (c) a bulk-triage console, (d) an audio/video/transcript/document reader with TTS read-along, (e) an AI analysis & Document Intelligence workbench, and (f) a launchpad to 7+ downstream routes—while **duplicating** search/filter/bulk UI in `/media-multi`, **siloing** native PDF/EPUB viewing in `/document-workspace`, and colliding with `/collections` (Reading List), `/items`, and `/media-collections/[collectionId]`.
   - **Your central job as consultant:** Evaluate `/media` end-to-end as a multimodal research library (benchmarking against Readwise Reader, Zotero, Raindrop, DevonThink, and NotebookLM) and propose a cohesive IA that eliminates chrome layering, resolves competing definitions of "Collections" and "Library", and bridges multimodal consumption cleanly.

---

## Grounding & Required Reading (Before Forming Judgments)

Inspect the repository's actual current implementation and governing docs:

### 1. Codebase Entry Points (`/media` & Sibling Surfaces)
- Next.js wrappers & route registries:
  - `apps/tldw-frontend/pages/media.tsx`, `apps/tldw-frontend/pages/media/[id]/view.tsx` (redirect shim to `/media?id=<id>`), `apps/tldw-frontend/pages/media-multi.tsx`, `apps/tldw-frontend/pages/media-trash.tsx`, `apps/tldw-frontend/pages/media-collections/[collectionId].tsx`
  - `apps/packages/ui/src/routes/option-media.tsx`, `option-media-multi.tsx`, `option-media-trash.tsx`, `option-media-collection.tsx`
- `/media` Page Shell & Left Rail:
  - `apps/packages/ui/src/components/Review/ViewMediaPage.tsx` (2,004 LOC)
  - `apps/packages/ui/src/components/Review/hooks/`: `useMediaSearch.ts`, `useMediaNavigationState.ts`, `useMediaSelection.ts`, `useMediaViewPreferences.ts`, `useMediaKeyboardShortcuts.ts`
  - `apps/packages/ui/src/components/Review/MediaCollectionManager.tsx`, `MediaBulkToolbar.tsx`, `MediaKnowledgeActions.tsx`
  - `apps/packages/ui/src/components/Media/`: `MediaIngestJobsPanel.tsx`, `SearchBar.tsx`, `FilterChips.tsx`, `FilterPanel.tsx`, `ResultsList.tsx`, `Pagination.tsx`, `JumpToNavigator.tsx`, `MediaLibraryStatsPanel.tsx`, `KeyboardShortcutsOverlay.tsx`
- Right Pane (`ContentViewer`, Read-Along, Intelligence, Versions & Modals):
  - `apps/packages/ui/src/components/Media/MediaSectionNavigator.tsx`
  - `apps/packages/ui/src/components/Media/ContentViewer.tsx` (2,041 LOC) & `Media/hooks/`: `useContentMetadata.tsx`, `useContentEditState.tsx`, `useContentRendering.tsx`, `useContentViewerModals.tsx`, `useReadingProgress.tsx`, `useTranscriptDisplay.tsx`
  - `apps/packages/ui/src/components/Media/read-along/` (`MediaReadAlongPopover.tsx`, `MediaReadAlongTransport.tsx`, `useMediaReadAlongSession.ts`)
  - `ContentViewerDocumentIntelligenceSection.tsx`, `ContentViewerActionModals.tsx`, `AnalysisModal.tsx`, `ContentEditModal.tsx`, `VersionHistoryPanel.tsx`, `DiffViewModal.tsx`
- Quick Ingest & Adjacent Library/Reading Routes:
  - `apps/packages/ui/src/components/Common/QuickIngestWizardModal.tsx` (and `QuickIngest/`)
  - `apps/packages/ui/src/components/Review/MediaReviewPage.tsx` (`/media-multi`), `MediaTrashPage.tsx` (`/media-trash`), `ConferenceCollectionReview.tsx`
  - Adjacent overlapping routes: `apps/tldw-frontend/pages/document-workspace.tsx`, `collections.tsx` (and `/reading` redirect), `items.tsx`, `content-review.tsx`, `claims-review.tsx`, `sources/new.tsx`

### 2. Design Docs, UAT Reviews, ADRs & Backend Endpoints
- `DESIGN.md`
- `Docs/Design/2026-10-04-media-ux-complete-design.md`, `Docs/Design/2026-06-14-media-page-uat-review.md`, `Docs/Design/2026-06-14-media-multi-page-uat-review.md`, `Docs/Design/2026-11-25-quick-ingest-modal-state-review.md`
- `Docs/Architecture/ingestion.md`, `Docs/Architecture/claims-extraction.md`
- Governing ADRs:
  - `Docs/ADR/007-research-workspace-canonical-first-slice-shell.md`, `008-workspace-split-key-persistence-and-indexeddb-offload.md`, `020-db-management-per-user-paths-and-content-backend.md`, `022-embeddings-api-and-media-pipeline.md`, `060-embeddings-durable-workflow-foundation.md`, `066-explicit-web-capture-and-refresh-snapshots.md`, `076-per-user-concurrency-quotas.md`, `100-document-workspace-chat-association.md`, `103-quick-ingest-collection-plan-identity.md`, `141-watchlists-cadence-ia-and-ecosystem-boundaries.md` (precedent for chrome & ecosystem boundary cleanup)
- Backend endpoints (for Backend-to-UI gap audit):
  - `tldw_Server_API/app/api/v1/endpoints/media/` (`__init__.py`, `collections.py`, `document_chats.py`, `document_rendering.py`, `navigation.py`, `versions.py`, `ingest_jobs.py`, `process_code.py`, `process_emails.py`, `process_mediawiki.py`)
  - `tldw_Server_API/app/api/v1/endpoints/media_embeddings.py`, `claims.py`

---

## Inspection Methodology & Evidence Discipline

1. **Combine live visual/interactive inspection with code inspection** whenever browser tooling and a local dev/preview server are available:
   - Inspect `/media` (and handoffs into Quick Ingest, `/media-multi`, `/media-trash`) across **Desktop (`1440×900`)**, **Compact Laptop (`1024×768`)**, and **Mobile (`390×844`)** in **Light** and **Dark** themes.
   - Exercise: empty library onboarding → Quick Ingest upload/URL → searching & filtering (Full-text vs Metadata, Favorites, Collections, Media vs Notes toggle) → inspecting video/audio (embedded player + clickable timestamps + TTS read-along) vs PDF/EPUB vs web article → Document Intelligence (Outline/Insights/References/Figures/Annotations) → AI Analysis + Version History/Diff → Bulk mode → `/media-multi` → `/media-trash` → keyboard navigation (`j/k`, `←/→`, `/`, `?`).
   - If browser automation or a live backend is unavailable, state that explicitly upfront and ground all observations in verified source code—never fabricate live UI claims.
   - If axe-core or `$impeccable critique` is available, use as supporting evidence; clean up any temporary server you start.
2. **Tag every finding's evidence provenance:**
   - `[Observed live]` | `[Verified in code]` (cite file & symbol) | `[Backend-UI gap]` | `[Hypothesis]`

---

## Evaluation Dimensions

Evaluate `/media` through **five user lenses**—(1) New user ingesting and reading their first PDF/video/article, (2) Knowledge researcher searching, annotating, and cross-referencing 500+ items, (3) Multimodal consumer listening/watching transcripts with read-along & timestamps, (4) Power user doing bulk triage, tagging, export & multi-item comparison, and (5) Keyboard-only, screen-reader, and mobile user:

1. **Chrome Budget, Visual Hierarchy & Stacked Strips**
   - Audit the vertical chrome stack above content (top `MediaCollectionManager` strip → Chapters/Sections feature-flag checkbox row → standalone `"Create study pack"` row → `MediaKnowledgeActions` row → `ContentViewer` header bar) and the nested scroll boxes (`Recent imports`, `Find media`, `Library tools` → `Library stats`) in the left rail. How much viewport remains for actual reading and browsing?
2. **Library Taxonomy & Route Ecosystem Boundaries**
   - Assess the overlap across **6 competing library/reading surfaces** (`/media`, `/media-multi`, `/media/[id]/view`, `/document-workspace`, `/collections`/`/reading`, `/items`, plus `/media-collections/[collectionId]` and `/content-review`).
   - Audit the **triple collision of "Collections"** (`/collections` Reading List vs `/media` browser-localStorage ID lists filtering only the current page vs server-backed `/api/v1/media/collections`), plus browsing `Notes` inside `/media` despite limited support.
3. **Search, Filtering & Scale Truthfulness**
   - Contrast power-user filter complexity (metadata operators, field boosts, exact phrase) against first-time clarity and truthfulness: client-side post-pagination filtering on `Favorites` and `Collection`, URL-param sync gaps, `ResultsList` `LayoutGrid` icon not being a real grid, and the open N+1 sequential `/progress` request pattern on page load.
4. **Multimodal Reading, Inspection & AI Analysis Ergonomics**
   - Compare audio/video inspection (64 MiB in-memory Blob player, clickable transcript timestamps, TTS read-along) against PDF/EPUB consumption (flat text with no link to `/document-workspace`!).
   - Audit `Document Intelligence` (especially side effects on expand—e.g. firing `POST /insights` alongside read tabs—and raw `window.prompt()` annotation editing), `AnalysisModal` ("Key claims" free-text prompt disconnected from structured Claims DB), `VersionHistoryPanel` / `DiffViewModal`, and inline keyword editing.
5. **Ingestion (`Quick Ingest`) & Cross-Page Handoff Continuity**
   - Evaluate the loop from `"Add media"` (`QuickIngestWizardModal`) → `Recent imports` → inspected item → downstream actions (`/chat`, `/knowledge`, `/research-workspace`, `/notes` [does it deep-link the created note?], `/flashcards`, `/media-multi`, `/media-trash` [verify `?from=media-multi&ids=` handling], and `Schedule source refresh` → Watchlists).
6. **Backend-to-UI Surface Gaps**
   - Evaluate high-value backend capabilities missing or buried on `/media`: per-media Embeddings status/regeneration/semantic search (`media_embeddings.py`), per-media extracted Claims & verification (`claims.py`), server-side durable Media Collections (`media/collections.py`), rich/version metadata editing, linked Document Chats & annotated-PDF export, and specialized processors (code/email/MediaWiki).
7. **Visual Craft, Accessibility & Responsive Design**
   - Alignment with `DESIGN.md`, light/dark contrast, WCAG 2.2 AA (focus order across split pane/drawers/modals, shortcuts overlay truthfulness—e.g., `Esc Esc` listed on `/media`, ARIA states, touch targets), and mobile 2-tab (`Results | Content`) ergonomics.

---

## Required Deliverable Structure

1. **Inspection Provenance & Scope Matrix** (viewports, themes, states, live vs code-only, tools, explicit limits).
2. **Executive Summary** (overall UX health verdict + **Top 5–7 Highest-Leverage Findings**).
3. **Heuristic & Cognitive Load Scorecard** (Nielsen's 10 Heuristics `0–4` table + Chrome/Strip & Route-Overlap Audit).
4. **Strengths Worth Protecting** (4–6 concrete strengths that must not regress).
5. **Detailed Findings** (grouped by: *A. Chrome, Layout & Visual Hierarchy*, *B. Taxonomy, Collections & Route Boundaries*, *C. Search, Filtering & Scale*, *D. Multimodal Reading, Intelligence & Analysis*, *E. Ingestion & Cross-Page Handoffs*, *F. Backend-to-UI Gaps*, *G. Responsive & Accessibility*) — each with **ID, Severity (`P0–P3`), Evidence Tag & Path, HCI Principle & Persona Impact, Concrete Recommendation, Effort (`S/M/L`)**.
6. **Target IA & Spatial Blueprint** (ASCII layout/zone map unifying `/media` chrome and clarifying ownership boundaries across `/media`, `/media-multi`, `/document-workspace`, `/collections`, and `/items`).
7. **Phased Incremental Roadmap** (**Horizon 0** Quick Wins & Chrome/Bug Cleanup → **Horizon 1** Unified Inspector IA, Format-Aware Handoffs & Server Collections → **Horizon 2** Semantic Search, Embeddings/Claims Surfacing & Media/Multi Consolidation).
8. **Open Product Decisions for the Owner** (3–6 crisp trade-offs with recommended defaults and rationale).
