# ADR-146: Document Workspace Deep-Reader IA, Optional PDF Highlight Geometry, Study Tool Boundaries, and Cross-DB Highlights Bridge

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (product decisions 1B, 2B, 3B, 4B, 5B)
**Related task:** TASK-16056
**Related spec/plan:** `IMPLEMENTATION_PLAN_document_workspace_ux_remediation.md`, `Docs/Design/document_workspace_generated_pdf_20261028.md`

## Decision

Establish `/document-workspace` as a distraction-free, evidence-grounded native PDF and EPUB deep-reading workbench aligned with [ADR-007](007-research-workspace-canonical-first-slice-shell.md), [ADR-020](020-db-management-per-user-paths-and-content-backend.md), [ADR-049](049-chat-history-selection-ownership.md), [ADR-100](100-document-workspace-chat-association.md), [ADR-143](143-media-library-ia-server-collections-and-multimodal-boundaries.md), and `DESIGN.md` by adopting five durable product and architectural rules:

1. **Generate Document Placement (Decision 1B):** Relocate `"Generate document"` (AI plain-text PDF drafting) out of the reader's primary top header bar into the `+ Open ▾` split menu (`From library`, `Upload PDF / EPUB`, `Generate PDF draft…`) and empty-state secondary actions, removing decorative `<Sparkles>` gloss and keeping the reader header focused on reading, navigation, sync, and focus controls.
2. **Optional PDF Highlight Geometry & Native Export (Decision 2B):** Extend `document_annotations` in per-user `Media_DB_v2` with optional nullable geometry and text-quote anchor fields (`rects_json`, `quote_prefix`, `quote_suffix`). PDF highlights captured in `/document-workspace` persist normalized page rectangles (`0..1` coordinate space), render translucent interactive highlight overlays directly on `PdfPage`, and export via PyMuPDF `page.add_highlight_annot(quads)` in `GET /api/v1/media/{id}/annotated-file`, while gracefully falling back to existing sticky-note page comments for legacy or coordinate-less rows and filtering non-page locations rather than failing export with HTTP 422.
3. **Canonical Study & Quiz Boundary (Decision 3B):** Repair the embedded `QuizPanel` onto the canonical authenticated `/api/v1/quizzes/generate` service (`@/services/quizzes.ts`) and unify it with Flashcards and Study Pack handoffs inside a single `Study` tab alongside direct `"Open in Quiz Studio ↗"` and `"Create Flashcards ↗"` bridges to `/quiz` and `/flashcards`, eliminating siloed IndexedDB quiz drift.
4. **Reader-First Chrome & Focus / Zen Mode (Decision 4B):** Auto-collapse `OptionLayout`'s global `ChatSidebar` to its `48px` rail on `/document-workspace` entry, hide `DocumentTabBar` when `<= 1` document is open, raise the simultaneous 3-pane threshold to `xl` (`≥1280px`) so `1024–1279px` laptops keep a readable canvas, eliminate double `More ▾` overflow tabs via fixed compact Left (`Explore`: `TOC | Pages | Figures | Refs | Info`) and Right (`Tools`: `Chat | Notes | Insights | Cite | Study`) rails, rename mobile/tablet `"Chat"` drawers and tabs to `"Tools"` with a mobile multi-document switcher, and provide a 1-click **Focus / Zen Mode (`Z`)** hiding outer shell chrome and side panes.
5. **Cross-DB Unified Highlights Read/Search Bridge (Decision 5B):** Preserve separate write tables (`Media_DB_v2.document_annotations` and `Collections_DB` `/reading/highlights`) per [ADR-020](020-db-management-per-user-paths-and-content-backend.md), while adding a cross-document `GET /api/v1/media/annotations` query endpoint and a unified read/search **All Highlights** aggregation view in the UI that surfaces both Document Annotations (deep-linking to `/document-workspace?open=<media_id>`) and Reading List Highlights (deep-linking to `/collections`).

## Context

An independent HCI/UX, code, and backend-to-UI audit of `/document-workspace` (`TASK-16056`) identified structural friction across deep reading, annotation honesty, document chat, study tools, responsive parity, and cross-route continuity:

- **Broken study contract & silent styling rot:** `useDocumentQuiz.ts` invoked raw unauthenticated `fetch("/api/v1/quizzes/generate")` with drifted request/response fields (`question_type`, `llm_provider`, `q.question`, `data.quiz_id`), rendering broken/blank quizzes; ~15 workspace components used undefined Tailwind utilities (`hover:bg-hover`, `bg-surface-hover`, `bg-bg-subtle`, `text-text-secondary`, `text-error`, `text-warning`) emitting zero CSS in both light and dark themes.
- **Canvas starvation & mobile/tablet parity breaks:** Four stacked top bars (~178px) plus `OptionLayout` `ChatSidebar` (`48–260px`) and desktop 3-pane layout at `1024px` squeezed the canvas to `148–360px` wide; two separate `More ▾` dropdowns hid `Pages`, `References`, `Cite`, and `Quiz` with disorienting tab-order jumping; mobile omitted `DocumentTabBar` completely and mislabeled the 4-tab right panel `"Chat"`.
- **EPUB & PDF reading friction:** EPUB typography changes wiped visual highlights, detached keyboard arrow listeners, and dropped chapter titles; `relocated` triggered a `currentPage` snap-back loop; switching away from `Contents` hung EPUB TOC loading indefinitely; PDFs lacked Fit-Width/Fit-Page, dark-mode glare relief, toolbar search triggers, progressive `Range` streaming (despite `/file` & `/stream` supporting `206`), and visual highlight overlays; and `DocumentPickerModal` fetched 50 unfiltered media items before client-side filtering, showing false-empty libraries.
- **Chat mental-model leaks & ecosystem cul-de-sac:** `DocumentChat` omitted `<ModelSelect />`, hid synced-vs-local tab state, lacked an `"Open in Chat ↗"` (`/chat?chat=<id>`) handoff, and `/document-workspace` lacked outbound links to `/media?id=<id>`, `/notes`, `/flashcards`, `/quiz`, and `/research-workspace` (and ignored `?media_id=<id>` from `EvidenceDrawer`). `useDocumentFigures` was unwired, `/navigation` TOC fallback was unused, and `/media` `manual:<ts>` annotations caused HTTP `422` crashes in `/annotated-file`.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep `"Generate document"` in the primary reader header | Clutters reading chrome with AI authoring and `<Sparkles>` gloss; `+ Open ▾` keeps it 1 click away where document creation/opening belongs. |
| Keep PDF highlights strictly page-only forever | Undermines core deep-reader expectations compared to Zotero/Readwise and creates a jarring parity cliff against EPUB's inline CFI highlights. |
| Remove embedded `QuizPanel` completely | Forces students to lose reading context for quick comprehension checks; fixing it onto the canonical Quizzes API with `/quiz` + `/flashcards` handoffs delivers both in-context checks and full spaced-repetition workflows. |
| Merge `Media_DB_v2.document_annotations` and `Collections_DB` highlights into one write DB | Violates `ADR-020` per-user DB boundaries and introduces unnecessary cross-DB migration risk when a read-only aggregation endpoint + UI bridge solves discovery cleanly. |

## Consequences

1. **Backward-Compatible Annotation Schema:** `document_annotations` gains nullable `rects_json`, `quote_prefix`, and `quote_suffix` columns (SQLite `ALTER TABLE` + Postgres migration) plus optional `rects`/`quote_prefix`/`quote_suffix` API fields. Legacy annotations without geometry continue working unchanged and export as sticky-note page comments.
2. **Range-Capable Seekable Streaming & Figures Enrichment:** `file.py`'s `partial_iterator` seeks directly when reading local file streams so `pdf.js` Range requests over signed stream tokens avoid full-file buffering; `document_figures.py` enriches extracted images with nearby captions and bounding boxes where available.
3. **Unified Reader IA & Accessibility Contract:** Left `Explore` (`TOC | Pages | Figures | Refs | Info`) and Right `Tools` (`Chat | Notes | Insights | Cite | Study`) eliminate double `More ▾` hide-and-seek; Zen Mode (`Z`) and auto-collapsed `ChatSidebar` protect reading immersion; keyboard shortcuts, resize separators, and `44px` coarse-pointer targets meet WCAG 2.2 AA.
4. **Bi-Directional Ecosystem Bridges:** `/document-workspace` accepts both `?open=<id>` and `?media_id=<id>`, offers explicit recovery to `/media?id=<id>` on unsupported/missing originals, links synced chats to `/chat?chat=<id>`, and connects highlights, insights, and documents to `/media`, `/notes`, `/flashcards`, `/quiz`, `/research-workspace`, and `/collections`.

## Follow-up

- `TASK-16056` tracks Horizons 0–2 implementation, backend `pytest`, frontend `vitest` + `tsc --noEmit`, and Bandit touched-scope verification.
- Related governing decisions: [ADR-007](007-research-workspace-canonical-first-slice-shell.md), [ADR-020](020-db-management-per-user-paths-and-content-backend.md), [ADR-049](049-chat-history-selection-ownership.md), [ADR-098](098-advisory-ui-design-drift-reporting.md), [ADR-100](100-document-workspace-chat-association.md), [ADR-142](142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md), [ADR-143](143-media-library-ia-server-collections-and-multimodal-boundaries.md), [ADR-144](144-flashcards-study-ecosystem-ia-srs-and-lifecycle-boundaries.md), [ADR-145](145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md).
