# Implementation Plan: `/document-workspace` UX Audit Remediation (TASK-16068 / ADR-146)

**ADR check:** `ADR required: yes` · `ADR path: Docs/ADR/146-document-workspace-reader-ia-pdf-geometry-and-study-boundaries.md` · Establishes durable Document Workspace IA, optional PDF highlight geometry persistence/export, canonical Quiz/Study boundary, Focus/Zen chrome policy, and cross-DB read-only All Highlights aggregation (Owner decisions 1B, 2B, 3B, 4B, 5B).

---

## Stage 1: Horizon 0 — Critical Fixes, Token Repair & Core Bridges
**Goal:** Eliminate P0/P1 functional breaks, undefined Tailwind tokens, false-empty picker traps, broken shortcuts, `/media` export 422 crashes, and missing bridges (`DocumentChat` `<ModelSelect />`, `"Open in Chat ↗"`, `"Open in Media"`, `useDocumentFigures`, `+ Open ▾` Generate placement, mobile/tablet `"Tools"` labeling).
**Success Criteria:**
- `useDocumentQuiz.ts` uses authenticated `@/services/quizzes.ts` (`generateQuiz`), canonical `question_types[]`, `api_provider`/`model`, `data.quiz.id`, `q.question_text`, resets on document switch, and `QuizPanel` links to `/quiz` and `/flashcards`.
- Zero undefined Tailwind classes (`hover:bg-hover`, `bg-surface-hover`, `bg-bg-subtle`, `text-text-secondary`, `text-error`, `text-warning`) remain in `DocumentWorkspace/`; raw AntD `<Alert>` replaced with `DesignSystemAlert`; `GenerateDocumentDialog` & `ExportAnnotationsModal` strings i18n-friendly.
- `DocumentPickerModal` queries server-side `media_types: ["pdf", "ebook"]` when `showAllMedia === false` and displays `"Continue reading (X%)"` progress via `POST /api/v1/media/progress/batch`.
- `DocumentWorkspacePage` supports `?open=<id>` and `?media_id=<id>`, renders inline recovery StatePanel with `/media?id=<id>` & `"Re-upload"` on 404/unsupported and `"Open Settings"` when disconnected, fixes `Cmd+[`/`Cmd+]` stale closure and locale-independent `Cmd+/`, fixes Help tips/tour without `window.location.reload()`, moves `"Generate document"` into `+ Open ▾` menu (no `<Sparkles>`), fixes tablet header drawer state & right drawer flex body, and renames `"Chat"` drawer/bottom tab to `"Tools"`.
- `DocumentChat` includes compact `<ModelSelect />`, Cloud/Local tab indicators, and `"Open in Chat ↗"` (`/chat?chat=<id>`) for synced server chats.
- `useDocumentFigures` is wired into a new `FiguresTab` in Left Sidebar, and `/media`'s `ContentViewerDocumentIntelligenceSection` renders `entry.data_url` `<img>` thumbnails.
- `/media` `manual:<ts>` annotations no longer crash `GET /api/v1/media/{id}/annotated-file` with HTTP `422` (backend skips/filters non-page annotations gracefully and reports count header).
- `ReferencesTab` debounces search (`300ms`), keeps search input mounted on 0 matches, and escapes LaTeX in BibTeX; `ViewerToolbar` page input supports clearing/typing; PDF thumbnail clicks exit grid mode.
**Tests:** Updated & new Vitest suites for `QuizPanel`, `DocumentChat`, `DocumentPickerModal`, `DocumentWorkspacePage`, `ReferencesTab`, `ViewerToolbar`, `FiguresTab`; backend pytest for `document_rendering.py` non-page annotation tolerance.
**Status:** Complete

---

## Stage 2: Horizon 1 — Deep-Reader Ergonomics, Unified Pane IA, Mobile Parity & Active Study
**Goal:** Deliver distraction-free reading (Zen Mode `Z`, auto-collapsed `ChatSidebar`, single-doc tab bar hiding, `xl` 3-pane breakpoint), eliminate double `More ▾` overflow tabs, fix all EPUB rendition/TOC regressions, add PDF Fit-Width/Fit-Page/Dark-Sepia/Search/PagesTab improvements, mobile doc switcher, WCAG 2.2 AA & 44px touch targets, enhanced selection/narration/citations, `/navigation` TOC fallback, and outbound ecosystem handoffs.
**Success Criteria:**
- `OptionLayout` collapses `ChatSidebar` on `/document-workspace` entry; Focus/Zen Mode (`Z`) hides outer shell chrome & side panes; `DocumentTabBar` hides when `<= 1` doc open; 3-pane simultaneous layout starts at `xl` (`1280px`).
- Left pane (`Explore`) displays `TOC | Pages | Figures | Refs | Info` cleanly without `More ▾` jumping; Right pane (`Tools`) displays `Chat | Notes | Insights | Cite | Study` cleanly without `More ▾` jumping; `CitationPanel` & `QuizPanel` replace clipped `<Segmented block>`.
- EPUB fixes: no location-snap loop, typography/spread changes preserve highlights/chapter title/keyboard nav, async post-render `locations.generate(1024)`, Zustand-backed EPUB TOC with `href` active matching, app-theme-aware default `epubTheme`, EPUB keyboard shortcuts (`Cmd+`/`-`/`0` -> font size, `Arrow` -> `rendition.prev/next`), `EpubSearch` ARIA labels & store sync.
- PDF ergonomics: `Fit Width` / `Fit Page`, Soft Dark / Sepia canvas filter, visible Search button in `ViewerToolbar`, cached `scale=1` page metrics, shared `PagesTab` pagination across all pages without double `<Document>` parse.
- Mobile document switcher dropdown in `WorkspaceHeader`; `44px` coarse-pointer touch targets; keyboard-operable `role="separator"` resize handles (`tabIndex={0}`, Arrow keys, `aria-valuenow/min/max`); `ReferencesTab` valid ARIA structure; complete `aria-label`/`aria-expanded`/`aria-controls`.
- `TextSelectionPopover` fixes stale location snapshot, adds `"Highlight + Note"` and `"Save to Notes"`; toolbar `"Add Page/Chapter Note"` works on touch & EPUB; `AnnotationsPanel` shows `"Saving…"` badge on pending cards, color picker in `EditNoteModal`, hides empty quote for `page_note`, `danger` delete button, EPUB sort wording, `"Ask AI"` & `"Save to Notes"` card actions.
- `TTSPanel` supports `"Read current page / chapter"` from toolbar, live `audioRef.current.playbackRate` updates, and a slim viewer mini-player bar while playing.
- `QuickInsightsTab` expands `max_content_length` (`8k/20k/50k`), resets mutation on doc switch, adds Copy & `"Save to Notes"`; `TableOfContentsTab` falls back to `GET /media/{id}/navigation`; `CitationPanel` includes DOI/venue/publisher/URL + `.bib` download + `font-mono`; `DocumentInfoTab` & `WorkspaceHeader` add `"Open in Media"`, `"Open in Research Workspace"`, `"Create Flashcards"`, `"Study Pack"`, `"Claims"` link.
**Tests:** Vitest tests covering Zen Mode, unified tabs, EPUB rendition/TOC state, PDF Fit/Dark modes, mobile doc switcher, keyboard separators, TTS live speed, and outbound handoffs.
**Status:** Complete

---

## Stage 3: Horizon 2 — Visual PDF Highlight Geometry, Seekable Range Streaming & Unified Highlights Bridge
**Goal:** Persist optional PDF highlight geometry and render interactive overlays + native PDF highlight export, enable seekable Range-streamed PDF loading, extract figure captions/bboxes, add cross-document `GET /api/v1/media/annotations`, and ship a unified read/search All Highlights bridge across Document Annotations and Reading List Highlights.
**Success Criteria:**
- Backend DB migration & repository (`document_workspace_schema.py`, `document_workspace_repository.py`, `schemas/document_annotations.py`, `document_annotations.py`) add optional nullable `rects_json` (`rects`), `quote_prefix`, `quote_suffix` to `document_annotations` (both SQLite & PostgreSQL schemas).
- Frontend `useTextSelection` captures normalized PDF page rects (`0..1`) + surrounding context; `PdfPage` renders translucent interactive highlight overlays (clicking focuses/edits card in `AnnotationsPanel`); `pdf_worker.py` emits native `page.add_highlight_annot(quads)` when `rects` are present and falls back to sticky-note page comments otherwise.
- `file.py` `partial_iterator` seeks directly on seekable file-backed streams; `DocumentWorkspacePage` uses `POST /api/v1/media/{id}/file-token` → signed Range stream URL for large PDFs (with fallback to `bgRequest` blob fetch when stream tokens are unavailable).
- `document_figures.py` extracts nearby caption text and bounding box (`bbox`) per PDF image; `GET /api/v1/media/annotations` provides paginated cross-document annotation listing/search (`q`, `color`, `media_id`, `annotation_type`); `DocumentInfoTab` surfaces Claims count (`GET /api/v1/claims/{media_id}`).
- Reading List `HighlightsList.tsx` & `AnnotationsPanel` expose a unified **"All Highlights"** search/filter bridge across Document Annotations and Reading List Highlights with deep links to `/document-workspace?open=<media_id>` and `/collections`.
**Tests:** Backend pytest (`test_document_workspace_adr146.py`) covering annotation geometry CRUD/sync, native PDF highlight export + legacy fallback + non-page filter, seekable Range streaming, figure caption/bbox extraction, and cross-document `GET /api/v1/media/annotations`; frontend Vitest for PDF highlight overlays and All Highlights bridge.
**Status:** Complete

---

## Stage 4: Verification, Security & Closure
**Goal:** Run full frontend + backend verification suites, Bandit touched-scope security gate, and update `TASK-16068` with evidence.
**Success Criteria:**
- Frontend: `vitest run` on all `DocumentWorkspace`, `Media`, and `Collections` affected tests passes; `tsc --noEmit` passes cleanly.
- Backend: `pytest` on all Document Workspace, Media, Annotations, Rendering, Figures, File streaming, and ADR-146 tests passes.
- Security: `bandit` on all touched Python files reports zero high/medium unresolved issues.
- Backlog task `TASK-16068` updated with implementation notes, touched files, verification evidence, and final summary.
**Status:** Complete
