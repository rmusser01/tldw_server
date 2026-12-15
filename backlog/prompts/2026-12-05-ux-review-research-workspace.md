# Senior HCI/UX Consultant Review: WebUI `/research-workspace` Page (NotebookLM-Style Workbench, Grounded Chat, Studio Artifacts, Discovery & Evidence Integrity)

## Role & Posture

Act as a **Senior / Staff HCI & UX Design Consultant** hired to conduct an independent, candid UI/UX audit and strategic design review of the WebUI's `/research-workspace` page.

- **Be direct, concrete, and evidence-backed.** Critique real workflow friction, domain leakage, trust/evidence gaps, control-plane clutter, and route fragmentation.
- **Read-only consultation:** Do **not** modify any repository files, create branches, or implement fixes during this review. Your deliverable is a consultant-grade audit report, target IA & spatial blueprint, and phased UX roadmap.
- **Respect `ADR-007` and `ADR-008`, but challenge UX compromises with evidence.** Acknowledge strong foundations so future work preserves them.

---

## Product Direction & Strategic Context

1. **Product role of `/research-workspace`:** Designated by `ADR-007` as the **canonical first-slice workspace shell** of `tldw_server`, `/research-workspace` is a NotebookLM-inspired 3-pane research workbench (`Sources` | `Chat` | `Studio`) for assembling source corpora, asking source-grounded questions, running literature/deep-research loops, collaborating via revocable shares (`?shared=<id>`), dispatching ACP/Agent tasks, and generating traceable work products & multimedia study outputs.
2. **Core UX tension you must evaluate:**
   - `/research-workspace` currently straddles **NotebookLM-style calm research synthesis** and a **developer/operator control plane** (~46,000 non-test LOC across 69 files, 18+ header kebab actions, 12 Studio outputs + 5 Work Products + Quick Notes + 6 nested settings groups, localStorage quota managers, migration hashes, ACP run history, sandbox diagnostics, telemetry/rollout % controls, and even character/roleplay chrome!).
   - Meanwhile, massive academic discovery backends (OpenAlex, Semantic Scholar, Crossref, arXiv, PubMed, bioRxiv/medRxiv, ClinicalTrials, Zotero) sit **unwired** from `/research-workspace`, while **8+ overlapping routes** (`/research`, `/workspaces`, `/knowledge`, `/document-workspace`, `/chat-workspace`, `/explainer`, `/presentation-studio`, `/audio-studio`, `/flashcards`, `/quiz`, `/notes`) compete for the same user intents.
   - **Your central job as consultant:** Audit `/research-workspace` from both first-minute usability and serious-researcher trust perspectives (benchmarking against Google NotebookLM, Elicit, Consensus, Perplexity Spaces, and Zotero + Obsidian), identifying how to restore calm, honest evidence integrity, and a coherent discovery-to-synthesis loop.

---

## Grounding & Required Reading (Before Forming Judgments)

Inspect the repository's actual current implementation and governing docs:

### 1. Codebase Entry Points (`/research-workspace` & Adjacent Routes)
- Entry points:
  - `apps/tldw-frontend/pages/research-workspace.tsx` → `apps/packages/ui/src/routes/option-research-workspace.tsx`
  - `apps/packages/ui/src/components/Option/ResearchWorkspace/ResearchWorkspaceRouteGate.tsx` (dispatches Local vs `?source_workspace_id=` vs `?shared=<id>`)
- Shell & Chrome (`apps/packages/ui/src/components/Option/ResearchWorkspace/`):
  - `index.tsx` (4,501 LOC), `WorkspaceHeader.tsx` (3,657 LOC), `WorkspaceBanner.tsx`, `WorkspaceStatusBar.tsx`, `WorkspaceShortcutsModal.tsx`, `WorkspaceCapabilityRemediation.tsx`, `ShareDialog.tsx`, `TransferSourcesModal.tsx`, `WorkspaceAgentTaskHandoffModal.tsx`, `WorkspaceACPHistoryModal.tsx`, `WorkspaceSandboxDiagnosticsPanel.tsx`
- Three Core Panes + Shared Recipient Mode:
  - `SourcesPane/`: `index.tsx` (2,963 LOC), `AddSourceModal.tsx` (2,365 LOC), `SourceFolderTree.tsx`, `SourceViewControls.tsx`, `SourceAdvancedControls.tsx`, `WebArticleCaptureModal.tsx`
  - `ChatPane/`: `index.tsx` (3,953 LOC), `retrieval-diagnostics.ts`
  - `StudioPane/`: `index.tsx` (3,287 LOC), `QuickNotesSection.tsx` (2,388 LOC), `WorkProductTemplateChooser.tsx`, `TraceableArtifactDetail.tsx`, `ArtifactModalContent.tsx`, `hooks/useArtifactGeneration.tsx` (3,924 LOC), `hooks/useAudioTtsSettings.tsx`, `hooks/useArtifactExport.tsx`
  - `SharedResearchWorkspace/index.tsx` (2-pane recipient view)
- Adjacent / Overlapping Routes:
  - `apps/tldw-frontend/pages/research.tsx` (standalone Deep Research Runs console), `workspaces.tsx` (`WorkspacesManagerPage`), `prototype-workspaces.tsx`, `knowledge.tsx`, `document-workspace.tsx`, `chat-workspace.tsx`, `explainer.tsx`, `presentation-studio.tsx`, `audio-studio.tsx`, `data-tables.tsx`, `flashcards.tsx`, `quiz.tsx`, `notes.tsx`
  - Nav metadata: `apps/packages/ui/src/routes/route-metadata.ts` (note `surface: "labs_beta"`), `apps/packages/ui/src/components/Layouts/header-shortcut-items.ts`

### 2. Reviews, Architecture Docs, ADRs & Backend Endpoints
- `DESIGN.md`, `Docs/Architecture/research.md`
- Critical evidence/capability reviews:
  - `Docs/Reviews/NotebookLM_Thread_Capability_Review_2026_10_02.md`
  - `Docs/Reviews/Claims_Integrity_Confirmation_2026_10_02.md`
  - `Docs/Design/Workspace_Canonical_Model_Decision_2026_05.md`, `Docs/Design/Workspace_Container_Contract_2026_06.md`, `Docs/Design/2026-07-13-research-source-coverage-shared-discovery-design.md`
- Governing ADRs:
  - `Docs/ADR/007-research-workspace-canonical-first-slice-shell.md`, `008-workspace-split-key-persistence-and-indexeddb-offload.md`, `003-jobs-vs-scheduler-default.md`, `016-acp-session-and-orchestration-persistence.md`, `023-data-tables-backend-storage-jobs-and-exports.md`, `047-per-user-audio-preset-ownership.md`, `053-rag-cross-source-fusion.md`, `057-workspace-chat-strict-startup-receipts.md`, `065-independent-notes-knowledge-provenance.md`, `066-explicit-web-capture-and-refresh-snapshots.md`, `090-configured-searx-egress-policy.md`, `113-revocable-recipient-share-library.md`
- Backend endpoints (for Discovery / Claims / Workspace gap audit):
  - `tldw_Server_API/app/api/v1/endpoints/research_workspace.py`, `workspaces.py`, `research_runs.py`, `research_discovery.py`, `paper_search.py`, `research.py`, `claims.py`, `study_suggestions.py`
  - `tldw_Server_API/app/core/External_Sources/zotero.py`

---

## Inspection Methodology & Evidence Discipline

1. **Combine live visual/interactive inspection with code inspection** whenever browser tooling and a local dev/preview server are available:
   - Inspect `/research-workspace` across **Desktop (`1440×900`)**, **Compact Laptop/Tablet (`1024×768` — drawer mode)**, and **Mobile (`390×844` — 3-tab mode)** in **Light** and **Dark** themes, plus the **Shared Recipient view (`?shared=<id>`)** if testable.
   - Exercise: new workspace / template creation → `AddSourceModal` (all 5 tabs including `"Search Server"`) → folder tree, saved views, source preview & annotations → drag-and-drop source scoping in Chat, RAG toggle, citations click, retrieval diagnostics → Studio generation settings, Work Products, NotebookLM outputs, Audio/Slides settings, `TraceableArtifactDetail`, Quick Notes → Deep Research launch/return loop → Header switcher, kebab menu, status bar storage/migration modals → keyboard shortcuts (`Alt+1/2/3`, `Cmd/Ctrl+K`, `Cmd/Ctrl+Z`, `?`).
   - If browser automation or a live backend is unavailable, state that explicitly upfront and base all findings on verified code/docs—never fabricate visual observations.
   - Clean up any temporary dev server you start.
2. **Tag every finding's evidence provenance:**
   - `[Observed live]` | `[Verified in code]` (cite file & symbol) | `[Backend-UI gap]` | `[Hypothesis]`

---

## Evaluation Dimensions

Evaluate `/research-workspace` through **five user lenses**—(1) First-time researcher expecting NotebookLM simplicity, (2) Academic / literature-review researcher needing trustworthy citations, BibTeX & paper discovery, (3) Multi-project knowledge worker organizing 50+ sources & artifacts across workspaces, (4) Power operator using Deep Research, ACP agent tasks & shared workspaces, and (5) Keyboard-only, screen-reader, and tablet/mobile user:

1. **First-Minute Clarity, 3-Pane Spatial Budget & Chrome Creep**
   - Audit the 3-pane layout (`Sources | Chat | Studio`), header bar + 18-item kebab menu, bottom `WorkspaceStatusBar`, and collapsed restore rails.
   - Inspect concrete **domain leakage & misplaced controls**: e.g., `Lorebook Activity` bar rendering in Research Chat, `BuddyManagementButton` & end-user **Telemetry/Confusion/Rollout % Override** controls in the header kebab, **Flashcard Deck selector** nested inside `Audio Settings`, `"Search Server"` tab executing Searx web search, and shortcut tooltip (`Cmd+1/3`) vs actual binding (`Alt+1/2/3`) mismatch.
2. **Evidence Integrity & Trust Honesty**
   - Evaluate whether the UI over-promises grounding compared to actual behavior: citation clicks focusing source rows without passage/chunk locators, ChatPane streaming an unverified final answer without a Claims toggle, only 3 of 12 Studio outputs passing through backend Claims verification, `TraceableArtifactDetail` lacking per-claim pass/fail inspection, BibTeX export emitting `@misc` with `addedAt` as year, and browser-local unanchored annotations.
   - How should progressive disclosure of verification status, confidence, and evidence provenance work so researchers know *exactly* what is verified vs unverified?
3. **Source Intake & Disconnected Research Discovery Loop**
   - Audit `SourcesPane` and `AddSourceModal` against the massive unwired discovery backend (`research_discovery.py`: OpenAlex, Semantic Scholar, Crossref, arXiv, PubMed, Zenodo, Figshare, OSF; `paper_search.py`: bioRxiv/medRxiv/PMC/IEEE/ACM + PDF ingest; `zotero.py`; and `/research` Deep Research runs, currently only launchable from literature artifacts in Studio).
   - How should intake unify file upload, My Media, web capture, academic/paper discovery, Zotero, and Deep Research without making `AddSourceModal` overwhelming?
4. **Studio Pane Ergonomics & Output Overload**
   - Audit the right pane packing Generation Settings + Claims Verifier + RAG Settings + Work Products + 12 NotebookLM Outputs + Slides Styles + Audio Settings + Generated Outputs list + `QuickNotesSection` into one narrow aside.
   - Evaluate artifact viewing/editing, regeneration (`Replace` vs `New version`), review states, audio overview customization, and outbound handoffs (e.g., Studio Flashcards saved to workspace decks with no link to `/flashcards`, Slides vs `/presentation-studio`, Quick Notes vs `/notes`).
5. **Local vs. Server Persistence Mental Model**
   - Audit how `ADR-008` split localStorage + server migration surfaces to users: `"Server Workspace <id> | Server context ready"`, localStorage MB usage bar + direct-delete storage modal, cross-tab conflict banners, Migration Recovery modal (`Migration ID`, `Manifest hash`, `Client deletion eligible`), local vs `/workspaces` server switcher, and local-only annotations. How can persistence/sync feel invisible and trustworthy?
6. **Canonical Shell (`ADR-007`) vs. Sibling Route Fragmentation**
   - Map the mental-model collisions across `/research-workspace`, `/research`, `/workspaces`, `/prototype-workspaces`, `/knowledge`, `/document-workspace`, `/chat-workspace`, `/explainer`, `/presentation-studio`, `/audio-studio`, `/flashcards`, `/quiz`, and `/notes`. Also assess the `labs_beta` nav status and desktop/tablet/mobile parity (including `?shared=<id>` recipient view).
7. **Visual Craft, Scale, Keyboard & Accessibility**
   - Alignment with `DESIGN.md`, light/dark contrast, WCAG 2.2 AA (focus order across 3 resizable panes, `Cmd/Ctrl+K` hijacking global command palette, duplicate `WorkspaceShortcutsModal` mounts, reduced motion, tablet drawer & mobile 3-tab ergonomics), and performance/scannability with 100+ sources and 30+ artifacts.

---

## Required Deliverable Structure

1. **Inspection Provenance & Scope Matrix** (viewports, themes, modes including `?shared=`, live vs code-only, tools, explicit limits).
2. **Executive Summary** (NotebookLM simplicity vs research depth verdict + **Top 5–7 Highest-Leverage Findings**).
3. **Heuristic & Cognitive Load Scorecard** (Nielsen's 10 Heuristics `0–4` table + Control-Surface & Domain-Leakage Audit).
4. **Strengths Worth Protecting** (4–6 concrete strengths—e.g., resizable 3-pane workspace, drag-and-drop source scoping, Deep Research auto-import loop, traceable artifact versions, revocable shares—that must not regress).
5. **Detailed Findings** (grouped by: *A. Chrome, Domain Leakage & Misplaced Controls*, *B. Evidence Integrity & Trust Honesty*, *C. Source Intake & Disconnected Discovery*, *D. Studio Pane & Artifact Ergonomics*, *E. Local/Server Persistence Mental Model*, *F. Route & Ecosystem Fragmentation*, *G. Visual Craft, Responsive & Accessibility*) — each with **ID, Severity (`P0–P3`), Evidence Tag & Path, HCI Principle & Persona Impact, Concrete Recommendation, Effort (`S/M/L`)**.
6. **Target Spatial & IA Blueprint** (ASCII 3-pane & disclosure-zone map separating calm default research flow from progressive-disclosure power/operator tools, plus clear handoff contracts with `/research`, `/workspaces`, `/knowledge`, `/document-workspace`, `/flashcards`, and `/notes`).
7. **Phased Incremental Roadmap** (**Horizon 0** Hygiene, Domain-Leak Removal & Truthful Copy/Shortcuts → **Horizon 1** Calm Studio/Header Reorganization, Passage Citations & Honest Evidence UI → **Horizon 2** Unified Academic/Paper/Zotero/Deep-Research Discovery & Server-First Persistence UX).
8. **Open Product Decisions for the Owner** (3–6 crisp trade-offs with recommended defaults and rationale).
