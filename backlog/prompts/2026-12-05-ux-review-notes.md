# Senior HCI/UX Consultant Review: WebUI `/notes` Page (Writing, Organization, Knowledge Graph, Tasks & Notes Studio)

## Role & Posture

Act as a **Senior / Staff HCI & UX Design Consultant** hired to conduct an independent, candid UI/UX audit and strategic design review of the WebUI's `/notes` page.

- **Be direct, concrete, and evidence-backed.** Avoid generic praise, filler, or rubber-stamping. Critique real writing friction, organizational/taxonomy confusion, visual chrome overload, mode-switching edge cases, data-trust gaps, and scaling bottlenecks.
- **Read-only consultation:** Do **not** modify any repository files, create branches, or implement fixes during this review. Your deliverable is a consultant-grade audit report, target IA & workspace blueprint, and phased UX roadmap.
- **Evaluate `/notes` as it exists TODAY—do not recycle historical audits.** A major UX audit ran on `2026-10-02` (`Docs/Design/2026-10-02-notes-chat-ux-review.md`, epic `#3101`) followed by multiple remediation waves through Nov–Dec 2026. Treat that doc purely as historical baseline: verify whether prior pain points are truly resolved in end-to-end UX, uncover residual or newly introduced issues, and focus heavily on higher-order craft, conceptual clarity, and long-term Second-Brain / PKM usability.
- **Respect deliberate data-safety and sync contracts, but challenge UX friction where evidence warrants.** Acknowledge strengths worth protecting so future iterations don't regress them.

---

## Product Direction & Strategic Context

1. **Product role of `/notes`:** `/notes` is `tldw_server`'s personal knowledge workspace ("Second Brain")—the durable hub where users capture, write, organize, link, synthesize, and study knowledge across the platform. Notes can be authored directly, clipped/imported (Markdown, JSON, CSV, Google Keep, folder sync), or captured with provenance from `/chat`, `/knowledge`, `/watchlists`, `/reading`, Document Workspace, the global `NotesDock`, and the browser extension sidepanel.
2. **Core UX tension you must evaluate:**
   - `/notes` has grown far beyond a simple Markdown scratchpad into a **multi-modal knowledge workbench** spanning:
     1. **Calm Writing & Editing** (Markdown vs. Rich/WYSIWYG input, Edit/Split/Preview, Outline/TOC, formatting + AI Assist, autosave/offline drafts/conflict recovery, attachments)
     2. **PKM & Organization** (FTS search, tags/keywords with Any/All matching, Saved Filters/Notebooks, Collections/Moodboards, Inbox/Pinned/Recent, Timeline, Trash + Undo, bulk actions)
     3. **Connected Knowledge & Graph** (`[[Wikilinks]]`, backlinks, manual links, Knowledge provenance & chat backlinks, interactive Graph Workspace with Semantic Indexing & AI Link Suggestions)
     4. **Actionable Tasks & Study Synthesis** (sync-backed Markdown checklists & task activity, **Notes Studio** Cornell/Grid/Lined study sheets with diagrams & print, Flashcards & Study Pack handoffs)
   - **Your central job as consultant:** Evaluate whether `/notes` currently feels like a **cohesive, calm, trustworthy writing & thinking environment** (benchmarking against Obsidian, Notion, Bear, Capacities, Apple Notes, and Readwise), or whether overlapping organizational primitives, stacked editor chrome, and multi-axis view modes fragment user focus and hide high-value capabilities.

---

## Grounding & Required Reading (Before Forming Judgments)

Inspect the repository's actual current implementation and governing docs rather than guessing:

### 1. Codebase Entry Points (`/notes` & Adjacent Surfaces)
- Next.js route & shared shell:
  - `apps/tldw-frontend/pages/notes.tsx` (document title sync)
  - `apps/packages/ui/src/routes/option-notes.tsx` (`/notes?note=<id>` URL sync, leave guard)
  - `apps/packages/ui/src/components/Notes/NotesManagerPage.tsx` (top-level orchestration, keyboard shortcuts, layout shell, inline undo)
- Sidebar, List & Organization (`apps/packages/ui/src/components/Notes/`):
  - `NotesSidebar.tsx`, `NotesListPanel.tsx`, `NotesListPanelEmptyStates.tsx`, `NotesCollectionControls.tsx` (Moodboards/Collections), `NotesTagFilterSelect.tsx`, `NotesBulkActionsBar.tsx`, `NotesTrashGuidance.tsx`, `NotesTrashSearch.tsx`, `KeywordPickerModal.tsx`
- Editor, Writing, Tasks, Provenance & Studio:
  - `NotesEditorPane.tsx`, `NotesEditorHeader.tsx`, `NotesSaveStatus.tsx`, `NotesServerUnavailableBanner.tsx`
  - `WikilinkSuggestionList.tsx`, `KnowledgeNoteHistory.tsx` (source provenance & restore)
  - `TaskChecklistToggle.tsx`, `TaskChecklistPreview.tsx`, `TaskActivityNotice.tsx`
  - `NotesStudioView.tsx`, `NotesStudioCreateModal.tsx`, `NotesStudioDiagramCard.tsx`
  - `NotesManagerOverlays.tsx`, `CollapsibleSection.tsx`
- Knowledge Graph Workspace:
  - `NotesGraphWorkspace.tsx`, `NotesGraphCanvas.tsx`, `NotesGraphToolbar.tsx`, `NotesGraphFilters.tsx`, `NotesGraphInspector.tsx`, `NotesGraphNotePreview.tsx`, `NotesGraphRelationshipsView.tsx`, `NotesGraphLegend.tsx`, `NotesGraphSettingsPopover.tsx`
  - Hooks: `hooks/useNotesGraphWorkspace.tsx`, `hooks/useNotesGraphSuggestions.tsx`, `hooks/useNotesSemanticIndex.tsx`, `hooks/useNotesEditorState.tsx`, `hooks/useNotesListManagement.tsx`
- Adjacent capture, dock & study surfaces (for cross-page workflow & IA coherence):
  - `apps/packages/ui/src/components/Common/NotesDock/` (floating/docked quick notes across pages)
  - `apps/packages/ui/src/routes/sidepanel-note-capture.ts` (extension sidepanel capture)
  - `apps/packages/ui/src/components/Common/Playground/chat-answer-note.ts` (Save-to-Notes from `/chat`)
  - `apps/packages/ui/src/components/DocumentWorkspace/DocumentViewer/PageNoteButton.tsx`
  - Outbound targets: `/chat` (linked conversation), `/flashcards`, `/quiz` (study pack), `/sources/new?preset=notes-folder-sync`, `/reading`, `/` (Home Control Center)

### 2. Design System, Architecture, Backend Endpoints & Governing ADRs
- `DESIGN.md`
- `Docs/Design/2026-10-16-notes-editor-outline-corrections.md` (current editor formatting, list continuation, rich-checkbox, outline, and split-scroll contract)
- `Docs/Design/2026-10-02-notes-chat-ux-review.md` (historical Oct 2026 baseline only—use to check for regressions or incomplete follow-through, NOT to duplicate old findings)
- `Docs/Architecture/notes-sync.md` (Sync v2 domains, encryption/conflict rules, verified gotchas)
- Governing ADRs (durable persistence/sync boundaries your UX recommendations must respect):
  - `Docs/ADR/031-notes-capability-sync-domains.md` (lossless canonical Markdown, separate sync domains)
  - `Docs/ADR/037-canonical-notes-link-sync-and-derived-graph-projections.md` (manual links vs. derived wikilinks/backlinks)
  - `Docs/ADR/038-canonical-notes-attachment-registry-and-blob-lifecycle.md` (attachment identity & blobs)
  - `Docs/ADR/039-canonical-notes-task-sync-and-derived-checklist-projections.md` (canonical `note_tasks` & `task_activity` vs. Markdown checklists)
  - `Docs/ADR/040-synchronized-moodboards-and-studio-authority.md` (Moodboards & Studio sidecars)
  - `Docs/ADR/065-independent-notes-knowledge-provenance.md` (independent `notes.provenance` sidecar)
- Backend API surface (for Backend-to-UI gap audit):
  - `tldw_Server_API/app/api/v1/endpoints/notes.py`
  - `tldw_Server_API/app/api/v1/endpoints/notes_tasks.py`
  - `tldw_Server_API/app/api/v1/endpoints/notes_graph.py`
  - `tldw_Server_API/app/api/v1/endpoints/notes_graph_suggestions.py`
  - `tldw_Server_API/app/api/v1/endpoints/notes_semantic_index.py`

---

## Inspection Methodology & Evidence Discipline

1. **Combine live visual/interactive inspection with code inspection** whenever browser tooling and a local dev/preview server are available:
   - Inspect `/notes` across **Desktop (`1440×900`)**, **Compact Laptop/Tablet (`1024×768`)**, and **Mobile (`390×844`)** in both **Light** and **Dark** themes.
   - Exercise key states & journeys:
     - First-run / empty state → creating a note from scratch or template → typing, formatting, checklist entry, `[[wikilink]]` insertion, saving, reloading via `/notes?note=<id>`
     - Mode matrix: `Edit` / `Split` / `Preview` × `Markdown` / `Rich (WYSIWYG)` × Outline (TOC) open/closed × `Notes Studio` view (especially in **Dark mode**, paper templates, stale/regenerate state)
     - Organization & search: FTS search + snippet highlight, tag filter (`Any`/`All`), Saved Filter/Notebook creation, Collection/Moodboard creation & adding notes, Timeline view, Pinned/Recent/Inbox, Bulk select (add tags + undo, export, delete), Trash search & Restore
     - Graph Workspace: switching to Graph, filtering by tag / radius / "Linked notes only", inspecting nodes, previewing a note beside the graph, generating/accepting/rejecting AI Graph Suggestions, returning to editor
     - Connections & Provenance: opening linked chat backlink, inspecting/restoring Knowledge provenance, creating/removing manual links
     - Resilience & Safety: dirty-navigation leave guard, offline/outage recovery callout, version conflict recovery, Move-to-Trash inline Undo, keyboard-only navigation (`Tab`, skip links, list arrow keys, `Cmd/Ctrl+S`, `?` shortcuts modal)
   - If browser automation or a live backend is unavailable, state that explicitly upfront, inspect all rendered component/layout/CSS/test code thoroughly, and check any existing captures under `Docs/Reviews/artifacts/` or `Docs/Product/WebUI/evidence/`—never fabricate visual observations.
   - If accessibility/design-audit tools (e.g., axe-core, `$impeccable critique` / detector) are available, use them as supporting evidence; clean up any temporary dev server you start.
2. **Tag every finding's evidence provenance:**
   - `[Observed live]` — verified visually/interactively in the rendered UI
   - `[Verified in code]` — verified directly in component/hook/CSS/API source (cite file paths & symbols)
   - `[Backend-UI gap]` — capability present in `notes*.py` / ADRs but missing, buried, or mismatched in UI
   - `[Hypothesis]` — plausible UX risk not directly executed (explain what would confirm it)

---

## Evaluation Dimensions

Evaluate `/notes` through **five user lenses**—(1) First-time note taker capturing quick thoughts, (2) Long-form writer / researcher synthesizing multi-source notes, (3) PKM / Second-Brain power user managing 500+ linked notes, tags, collections & graph, (4) Student / learner using checklists, Notes Studio, flashcards & study packs, and (5) Keyboard-only, screen-reader, and mobile user—across these dimensions:

### 1. Conceptual Model, Taxonomy & Organization Architecture
- **Organizing primitive sprawl:** Evaluate the overlap and clarity between **Tags/Keywords**, **Notebooks / Saved Filters** (keyword-backed filters), **Collections / Moodboards** (explicitly curated note sets—currently only populated via `"Add open note"` inside Collection view), **Inbox**, **Pinned**, **Recent**, **Timeline**, **Links/Backlinks**, and **Synced Folders**. Can a user build an effortless mental model, or do these overlap and compete?
- **Sidebar density & discoverability:** `NotesSidebar.tsx` is ~1,500 lines handling search, tips, views (`List`/`Timeline`/`Collection`/`Graph`), Active/Trash toggle, sort, filters, Notebooks, Moodboards, Pinned/Recent, bulk actions, import/export, and pagination. Assess visual hierarchy, scroll behavior, and filter/view state clarity.

### 2. Writing Surface Calm, Chrome Budget & Editor Ergonomics
- **Calm writing space vs. stacked chrome:** Audit everything above/around the writing canvas in `NotesEditorPane` + `NotesEditorHeader` (header buttons, save pill, backlink/provenance chips, task notices, offline/monitoring notices, tag bar, formatting + AI Assist + Markdown/Rich toolbar, collapsible Outline, collapsible Connections, Studio banner). How much vertical viewport remains for actual writing on a 13" laptop (`1440×900` / `1024×768`) and mobile (`390×844`)?
- **Multi-axis mode clarity:** Evaluate `Markdown` vs. `Rich/WYSIWYG` × `Edit` / `Split` / `Preview` × `Notes Studio`:
  - Are mode toggles clear and lossless? How graceful is formatting, checklist continuation, fenced code, Mermaid, tables, attachments, and bidirectional Split scrolling?
  - Does AI Assist (summarize/rewrite/title suggestion + strategy picker + Undo Assist) feel integrated and trustworthy without interrupting writing flow?
- **Long-document & multi-note workflows:** Outline/TOC ergonomics, large-note preview guardrails, in-note find, switching rapidly between notes (no tabs/pinned split-note compare?), and keyboard-first editing speed.

### 3. Data Safety, Save State Honesty, Sync & Recovery
- **Save status & trust:** Evaluate `NotesSaveStatus`, autosave timing, dirty leave-guard, the verified-ownership save lock (`"Saving is unavailable until your account is verified"`), consecutive offline draft queuing, and version conflict recovery (`Keep my version` / `Take their version` / `Copy my text` / `Load latest`). Is every state honest, reassuring, and jargon-free?
- **Trash, Undo & Provenance (`ADR-065`):** Evaluate Move-to-Trash inline Undo, Trash browsing/restoration, and `KnowledgeNoteHistory` (viewing and restoring deleted source provenance). Is source provenance clear without cluttering ordinary personal notes?

### 4. Connected Knowledge: Wikilinks, Graph Workspace & Semantic Discovery
- **In-editor linking:** `[[Wikilink]]` autocomplete, missing-link affordance, rename propagation, and the Connections panel (Sources, Manual Links, Related, Backlinks)—how frictionless is creating, navigating, and pruning links?
- **Graph Workspace (`NotesGraphWorkspace.tsx`):** Does the Graph genuinely help users explore clusters, discover orphan notes, preview content, and review **AI Graph Suggestions** (generate/accept/reject/reset)—or do controls, node caps, radius sliders, and switching back to the editor create friction? How discoverable is **Semantic Indexing**?

### 5. Tasks, Notes Studio & Study Workflows
- **Task-backed checklists (`ADR-039`):** Evaluate creating/toggling `- [ ]` tasks, `TaskChecklistToggle` / `TaskActivityNotice` / reconciliation & conflict banners. Are users confused by the difference between plain Markdown checkboxes and synced canonical tasks? What is missing without a cross-note Tasks view?
- **Notes Studio (`ADR-040`):** Evaluate creating/viewing Cornell/Grid/Lined study sheets (`NotesStudioCreateModal`, `NotesStudioView`, `NotesStudioDiagramCard`), the hardcoded warm-paper styling (`#fffdf8`) inside **Dark Mode**, the `"Markdown-only"` notice, staleness/regeneration flow, paper-size/print ergonomics, and handoffs to **Flashcards** & **Study Packs**.

### 6. Cross-Surface Continuity, Import/Export & Ecosystem Coherence
- Evaluate continuity across **NotesDock**, **Extension Sidepanel Note Capture**, **Save to Notes** (from `/chat`, `/knowledge`, `/watchlists`, `/reading`, Document Workspace), **Open Linked Chat**, **Folder Sync** (`/sources/new?preset=notes-folder-sync`), and **Home Continue Working** (`/`).
- Evaluate Import/Export ergonomics (Markdown/JSON/CSV, Google Keep import/export discoverability, bulk export progress/cancel, Print/PDF fidelity).

### 7. Visual Craft, Scale, Accessibility & Responsive Design
- **Visual cohesion:** Alignment with `DESIGN.md` semantic tokens (Ant Design chrome vs. design-system primitives, typography/reading measure, dark-mode fidelity—especially Rich editor, Graph canvas, and Notes Studio paper).
- **Scale resilience:** Experience at 500–2,000+ notes, 100+ tags, 20+ collections/moodboards, and very long notes (list pagination hints, search performance, graph readability).
- **Accessibility & Responsive (`1024px` & `390px`):** WCAG 2.2 AA compliance (contrast, skip links, focus management across mobile sidebar drawer/modals/inline undo, ARIA combobox for wikilinks, status live regions, touch targets `>=44px`), and mobile writing ergonomics.

### 8. Backend-to-UI Surface Gaps
- Identify high-value capabilities already built in `notes.py`, `notes_tasks.py`, `notes_graph.py`, `notes_graph_suggestions.py`, `notes_semantic_index.py`, and Sync v2 that are missing, half-wired, or buried in `/notes` (e.g., cross-note Tasks inbox/activity feed, note version/revision history diff & restore, attachment manager/gallery, semantic-index controls, visual Moodboard curation/multi-note add, Sync v2 conflict/status visibility).

---

## Required Deliverable Structure

Organize your report so a product & engineering lead can act on it immediately:

1. **Inspection Provenance & Scope Matrix**
   - Table of what was inspected (viewports, themes, editor/view modes, live vs. code-only, tools run, explicit limits/unverified areas).
2. **Executive Summary**
   - Overall UX Health Assessment across the 4 core pillars (Writing Calm, Organization & Search, Connected Knowledge/Graph, Tasks & Notes Studio).
   - **Top 5–7 Highest-Leverage Findings** ranked by user impact.
3. **Heuristic & Cognitive Load Scorecard**
   - Nielsen's 10 Usability Heuristics table (`0–4` score or `n/a`, plus concrete key issue per heuristic).
   - Chrome, Mode & Concept Audit (counting competing organizing primitives, stacked editor header/toolbar rows, and mode-matrix collisions).
4. **Strengths Worth Protecting**
   - 4–6 concrete things `/notes` already does well (e.g., URL-addressable notes, versioned autosave/offline drafts/conflict safeguards, Move-to-Trash inline undo, lossless Markdown + independent provenance/sync contracts, skip links/keyboard groundwork) that must not regress.
5. **Detailed Findings** (grouped into: *A. Organization, Taxonomy & Sidebar IA*, *B. Writing Calm, Editor Modes & Ergonomics*, *C. Data Safety, Save States & Provenance*, *D. Wikilinks, Graph & Semantic Discovery*, *E. Tasks, Notes Studio & Study Flows*, *F. Visual Craft, Dark Mode, Scale, Responsive & Accessibility*, *G. Backend-to-UI & Cross-Surface Gaps*)
   - For each finding include:
     - **ID & Title**
     - **Severity:** `P0 Blocker` / `P1 High` / `P2 Medium` / `P3 Polish`
     - **Evidence & Location:** `[Observed live | Verified in code | Backend-UI gap | Hypothesis]` + exact file path/component/mode
     - **What & Why It Matters:** Specific HCI principle (e.g., *Match Between System and Real World*, *Recognition over Recall*, *Gulf of Evaluation*, *Error Prevention*, *Progressive Disclosure*, *Aesthetic & Minimalist Design*) and affected persona(s)
     - **Concrete Recommendation:** Specific interaction/UI change + **Rough Effort (`S` / `M` / `L`)**
6. **Target Workspace & IA Blueprint**
   - A concise structural map (ASCII layout or zone table) proposing a cleaner long-term layout and taxonomy for `/notes`—explicitly resolving:
     - **Organization taxonomy** (how Tags, Saved Filters/Notebooks, Collections/Moodboards, Inbox/Pinned/Recent, and Folders relate without overlap)
     - **Editor chrome & progressive disclosure** (bringing `/notes` up to a calm writing-space bar while keeping Tasks, Outline, Connections, Provenance, AI Assist, and Studio one click away)
     - **Graph, Tasks & Studio placement** (how full-pane vs. split/inspector views coexist cleanly)
7. **Phased Incremental Roadmap**
   - **Horizon 0 (Quick Wins & Craft Fixes):** High-impact visual, dark-mode, copy, chrome-decluttering, and a11y fixes within current components.
   - **Horizon 1 (Taxonomy Clarity & Calm Writing Overhaul):** Clarifying Collections/Notebooks/Tags, streamlining editor chrome & mode transitions, elevating Moodboard/Collection curation and Notes Studio polish.
   - **Horizon 2 (Second-Brain Depth & Surfaced Backend Capabilities):** Cross-note Tasks view, version/revision history & diff, attachment management, deeper Graph/Semantic Suggestions workflow, and unified NotesDock ↔ `/notes` ↔ `/chat` ↔ `/reading` continuity.
   - Note which governing ADRs (`031`, `037`, `038`, `039`, `040`, `065`) each horizon must preserve.
8. **Open Product Decisions for the Owner**
   - 3–6 crisp design/product trade-offs that require an owner decision before specs begin (with recommended default + brief rationale for each).
