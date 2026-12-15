# Senior HCI/UX Consultant Review: WebUI `/prompts` Page (Personal Library, Recipes, Sync, Copilot, Prompt Studio & Cross-App Prompt Ecosystem)

## Role & Posture

Act as a **Senior / Staff HCI & UX Design Consultant** hired to conduct an independent, candid UI/UX audit and strategic design review of the WebUI's `/prompts` page (superseding the historical Feb 2026 review `Docs/Product/UX_REVIEW_PROMPT_PROMPTS_PAGE.md`).

- **Be direct, concrete, and evidence-backed.** Critique real authoring fragmentation, dual-backend mental-model leaks, duplicate chrome, missing AI-assist parity, and cross-app prompt sprawl.
- **Read-only consultation:** Do **not** modify any repository files, create branches, or implement fixes during this review. Your deliverable is a consultant-grade audit report, target IA & authoring blueprint, and phased UX roadmap.
- **Evaluate `/prompts` as it exists in Dec 2026—not Feb 2026:** Since Feb 2026, `/prompts` gained a full-page split-preview editor, Gallery view, Sidebar + Smart Collections + Filter Presets, Structured Prompt Schema v1, Schema v2 Recipes, Conflict Resolution, Batch Sync, CSV/Markdown export, Quick Test, Trash improvements, unified `/prompt-studio` tab routing, and a separate `/settings/prompt` Workflow Prompts system. Audit the *current* result critically, including where rapid accretion created new inconsistencies.

---

## Product Direction & Strategic Context

1. **Product role of `/prompts`:** `/prompts` is `tldw_server`'s unified prompt management and engineering hub, hosting four workspaces (`Custom`, `Copilot`, `Studio`, `Trash`) that span everyday personal prompt templates, reusable structured recipes, browser-extension copilot prompts, and a full **Prompt Studio** evaluation/optimization workbench (Projects, Versioned Prompts, Test Cases, Evaluations, Optimizations).
2. **Core UX tension you must evaluate:**
   - `/prompts` spans **two very different worlds**—a **lightweight personal prompt library** (save, organize, copy/use in `/chat` in 2 clicks) and a **full prompt-engineering IDE** (PromptLayer / LangSmith / Anthropic Workbench style versioning, datasets, evals, and multi-strategy optimization)—while competing with **five other prompt-related routes** (`/prompt-studio` legacy nav entry, `/settings/prompt` 26 Workflow Prompts, `/chat` PromptSelect + PromptAssist, `/skills`, `/characters`, and `/evaluations`).
   - Underneath the hood, growth across 2026 left **three divergent prompt editors** on `/prompts`, **two disconnected server databases** (`Dexie ↔ PromptStudioDatabase` vs `Prompts_DB` used by Collections, CSV/MD Export & Chat's server library), and **Prompt Assist ("Improve prompt" + inline diff)** wired into `/chat` but completely absent from `/prompts`!
   - **Your central job as consultant:** Audit `/prompts` across both personal-library speed and engineering-workbench depth, pinpoint where split editors, split backends, and duplicate filters hurt users, and define a clean consolidated IA + ecosystem boundary.

---

## Grounding & Required Reading (Before Forming Judgments)

Inspect the repository's actual current implementation and governing docs:

### 1. Codebase Entry Points (`/prompts` & Adjacent Prompt Surfaces)
- Routes & settings:
  - `apps/tldw-frontend/pages/prompts.tsx` → `apps/packages/ui/src/routes/option-prompts.tsx`
  - `apps/tldw-frontend/pages/prompt-studio.tsx` (redirect shim; check `apps/packages/ui/src/components/Layouts/header-shortcut-items.ts` still listing it)
  - `apps/tldw-frontend/pages/settings/prompt.tsx` (`ServicePromptsSettings.tsx`, 2,190 LOC — 26 Workflow prompts)
  - `apps/tldw-frontend/pages/settings/prompt-studio.tsx` (`Option/Settings/prompt-studio.tsx`)
- Main `/prompts` Workspace (`apps/packages/ui/src/components/Option/Prompt/`):
  - `PromptsWorkspace.tsx`, `index.tsx` (3,376 LOC — monolithic `PromptBody`)
  - Navigation & filtering: `PromptSidebar.tsx`, `SmartCollections.tsx`, `FacetedFilters.tsx`, `FilterPresets.tsx`, `PromptListToolbar.tsx`, `PromptBulkActionBar.tsx`, `PromptListTable.tsx`, `PromptGalleryCard.tsx`, `PromptActionsMenu.tsx`, `PromptInspectorPanel.tsx`, `PromptStarterCards.tsx`, `ContextualHint.tsx`, `ConflictResolutionModal.tsx`, `ProjectSelector.tsx`
  - **The 3 Editors & Structured/Recipe Builders**:
    - `PromptFullPageEditor.tsx` + `PromptEditorPreview.tsx` + `Structured/StructuredPromptEditor.tsx`
    - `PromptDrawer.tsx` (1,230 LOC — still mounted for `?prompt=` deep-links, Command Palette search & Copilot copy)
    - `Studio/Prompts/PromptEditorDrawer.tsx`
  - Prompt Studio (`Studio/`): `StudioTabContainer.tsx`, `QueueHealthWidget.tsx`, `Projects/ProjectsTab.tsx`, `Prompts/{StudioPromptsTab.tsx,VersionHistoryDrawer.tsx,ExecutePlayground.tsx}`, `TestCases/{TestCasesTab.tsx,TestCaseBulkPanel.tsx,TestCaseGenerateModal.tsx,TestCaseRunModal.tsx,TestRunHistoryDrawer.tsx}`, `Evaluations/{EvaluationsTab.tsx,CreateEvaluationWizard.tsx,EvaluationDetailPanel.tsx}`, `Optimizations/{OptimizationsTab.tsx,CreateOptimizationWizard.tsx,CompareStrategiesModal.tsx,OptimizationProgressPanel.tsx,strategyMetadata.ts}`
  - Hooks & palette: `hooks/{usePromptEditor.tsx,usePromptSync.tsx,usePromptFilteredData.tsx,usePromptCollections.tsx,usePromptImportExport.tsx}`, `usePromptPaletteCommands.ts`
  - Orphaned/drift code to note: `PromptKeyboardShortcutsPanel.tsx`, `Option/PromptStudio/PromptStudioPlaygroundPage.tsx`, `PromptBodyContainer.tsx`
- Adjacent Prompt Surfaces Outside `/prompts`:
  - `apps/packages/ui/src/components/Common/PromptSelect.tsx` (1,344 LOC — `/chat` picker merging Dexie + `/api/v1/prompts`)
  - `apps/packages/ui/src/components/Common/PromptAssist/` (`PromptAssistPanel.tsx`, `PromptDiff.tsx`, `recipes/SingleFieldRecipeEditor.tsx`) — live in `/chat`, **not** in `/prompts` editors
  - Adjacent ecosystem routes: `/skills`, `/characters`, `/evaluations`

### 2. Design Docs, Historical Baseline, ADRs & Backend Endpoints
- `DESIGN.md`
- Historical baseline & specs:
  - `Docs/Product/UX_REVIEW_PROMPT_PROMPTS_PAGE.md` & `Docs/Product/UX_REVIEW_PROMPTS_PAGE.md` (Feb 2026 baseline)
  - `Docs/Plans/2026-03-10-prompt-schema-foundation-design.md` (Structured v1)
  - `Docs/superpowers/specs/2026-07-12-user-customizable-service-prompts-design.md` & `Docs/Design/service-prompt-inventory.md`
  - `Docs/superpowers/specs/2026-07-22-chat-prompt-improvement-recipes-design.md` (Prompt Assist + Recipes v2)
  - `Docs/Design/2026-09-23-prompt-studio-db-consolidation-design.md`
- Governing ADRs:
  - `Docs/ADR/055-prompt-studio-db-single-implementation.md`, `003-jobs-vs-scheduler-default.md`, `020-db-management-per-user-paths-and-content-backend.md`, `025-llm-provider-adapter-routing-and-overrides.md`, `012–015` & `120` (standalone `/evaluations` boundary), `092-postgresql-skills-registry-owner-boundary.md`, `098-advisory-ui-design-drift-reporting.md`
- Backend endpoints (for Backend-to-UI gap audit):
  - `tldw_Server_API/app/api/v1/endpoints/prompts.py`, `service_prompts.py`
  - `tldw_Server_API/app/api/v1/endpoints/prompt_studio/` (`prompt_studio_projects.py`, `prompt_studio_prompts.py`, `prompt_studio_test_cases.py`, `prompt_studio_evaluations.py`, `prompt_studio_optimization.py`, `prompt_studio_status.py`, `prompt_studio_websocket.py`)

---

## Inspection Methodology & Evidence Discipline

1. **Combine live visual/interactive inspection with code inspection** whenever browser tooling and a local dev/preview server are available:
   - Inspect `/prompts` across **Desktop (`1440×900`)**, **Compact Laptop (`1024×768`)**, and **Mobile (`390×844`)** in **Light** and **Dark** themes (plus offline/disconnected state if testable).
   - Exercise: empty state + Starter Cards → creating/editing a plain prompt, converting to Structured v1, and creating a Recipe v2 in `PromptFullPageEditor` → opening a `?prompt=` link or Copilot copy to compare `PromptDrawer` → `PromptInspectorPanel` → filtering via Sidebar vs Toolbar + Collections bar + Filter Presets → `Use in chat` (with & without `{{var}}`) + `Quick test` → Sync push/pull/conflict modal → `Copilot` tab → `Studio` (all 5 sub-tabs, `VersionHistoryDrawer`, `ExecutePlayground`, Test Cases bulk/generate/run, Evaluations wizard, Optimizations wizard/compare) → `Trash` (search, countdown, bulk restore, Empty Trash) → keyboard shortcuts (`N`, `/`, `?`, `Enter`, `Space`, `E`, `Cmd/Ctrl+S`, `Cmd/Ctrl+1–5`) and global Command Palette.
   - If browser automation or a live backend is unavailable, state that explicitly upfront and ground all findings in verified code—never fabricate live UI claims.
   - Clean up any temporary dev server you start.
2. **Tag every finding's evidence provenance:**
   - `[Observed live]` | `[Verified in code]` (cite file & symbol) | `[Backend-UI gap]` | `[Hypothesis]`

---

## Evaluation Dimensions

Evaluate `/prompts` through **five user lenses**—(1) Everyday chat user saving & reusing 10–30 favorite prompts, (2) Power prompt librarian organizing 200+ templates/recipes with tags, collections & sync, (3) Prompt engineer iterating on versioned prompts, golden test cases, evals & optimizations in Studio, (4) Power user customizing system/workflow/copilot prompts across the app, and (5) Keyboard-only, screen-reader, and mobile user:

1. **Authoring Fragmentation: Three Editors & Three Prompt Formats**
   - Audit the user journey across **3 divergent editors** (`PromptFullPageEditor` vs `PromptDrawer` vs Studio `PromptEditorDrawer`) and **3 representations** (Legacy system/user, Structured v1 blocks, Schema v2 Recipes)—including Command Palette opening *different* editors for static (`?edit=`) vs search (`?prompt=`) hits, one-way conversion, raw JSON textareas for Few-Shot/Modules in Studio, and missing feature parity across editors.
2. **Storage & Sync Mental Model (`Dexie` ↔ `PromptStudioDatabase` vs `Prompts_DB`)**
   - Audit how the **dual server backend** leaks into UX: Custom prompts sync to Prompt Studio, while Collections and CSV/Markdown Export hit `/api/v1/prompts` (`Prompts_DB`, skipping local-only prompts and missing collection rename/remove/delete), and `/chat`'s `PromptSelect` merges Dexie + `/api/v1/prompts`.
   - Evaluate Sync UX: 4 sync states, `ConflictResolutionModal` (cards vs inline diff), `ProjectSelector`, offline degradation, and split Studio Settings (inline popover vs `/settings/prompt-studio`).
3. **Browsing, Filtering, Collections & Core Action Discoverability**
   - Audit the `"Collections"` naming collision (sidebar `SmartCollections` vs top-bar server `All collections`), duplicated & diverging filters between `PromptSidebar` and `PromptListToolbar`, desktop vs mobile workspace-switcher asymmetry (mobile loses Smart Collections, Sync Status, and Mixed filters; desktop loses disabled states & pending-sync badge), Table vs Gallery (bulk bar disappears in Gallery), and `Use in chat` buried inside the `...` overflow menu (`inlineUseInChat={false}`).
4. **Prompt Studio Engineering Ergonomics & Disconnected AI Assistance**
   - Audit Studio's 5-tab workflow (`Projects → Prompts → Test Cases → Evaluations → Optimizations`), `ExecutePlayground`, `VersionHistoryDrawer` (stacked cards instead of inline word/line diff despite `PromptDiff.tsx` existing in `Common/PromptAssist/`!), strategy list mismatch (backend 4 vs fallback 6 vs TS types 9), and the glaring gap that **`PromptAssist` ("Improve prompt" + diff/findings) lives only in `/chat`**, leaving zero AI critique/improvement inside `/prompts` editors.
5. **Cross-Ecosystem Prompt Fragmentation**
   - Map the mental-model confusion for a user asking *"Where do I edit the prompt that controls X?"* across `/prompts` (`Custom`, `Copilot`, `Studio`), `/prompt-studio` (still listed separately in top nav under Research!), `/settings/prompt` (26 Workflow prompts with zero cross-link from `/prompts`), `/chat` (`PromptSelect` + `PromptAssist`), `/skills`, `/characters`, and `/evaluations`.
6. **Backend-to-UI Surface Gaps (Dec 2026 Delta)**
   - Audit high-value backend capabilities still unused or half-wired on `/prompts`: server-side FTS (`POST /api/v1/prompts/search`), `PromptAssist` (`POST /api/v1/prompts/improve`), Prompts DB version history/restore (`GET/POST /prompts/{id}/versions`), server usage tracking (`POST /prompts/{id}/use`), full Collections CRUD, `GET /projects/stats/{id}`, `GET /optimizations/history/{id}`, and prompt generation/Studio project export.
7. **Visual Craft, Scale, Shortcuts & Accessibility**
   - Alignment with `DESIGN.md`, light/dark contrast, WCAG 2.2 AA (focus return from full-page editor/drawers/inspector, `PromptListTable` `Space` binding vs orphaned `PromptKeyboardShortcutsPanel.tsx` vs inline 4-item `?` modal, touch targets), client-side search performance at 500+ prompts, and mobile editing ergonomics.

---

## Required Deliverable Structure

1. **Inspection Provenance & Scope Matrix** (viewports, themes, tabs/editors, live vs code-only, tools, explicit limits).
2. **Executive Summary** (overall UX health across Library vs Studio + **Top 5–7 Highest-Leverage Findings**).
3. **Heuristic & Cognitive Load Scorecard** (Nielsen's 10 Heuristics `0–4` table + Editor/Filter/Backend-Split Audit).
4. **Strengths Worth Protecting** (4–6 concrete strengths—e.g., Starter Cards, live variable preview & token counters, conflict resolution safeguards, Trash 30-day countdown + bulk restore, Studio WS/queue health, Execute Playground model picker—that must not regress).
5. **Detailed Findings** (grouped by: *A. Editor & Format Fragmentation*, *B. Storage, Sync & Dual-Backend Confusion*, *C. IA, Navigation, Filters & Core Actions*, *D. Prompt Studio & Missing AI Assist*, *E. Cross-Ecosystem Prompt Sprawl*, *F. Backend-to-UI Gaps*, *G. Visual Craft, Shortcuts, Scale & Accessibility*) — each with **ID, Severity (`P0–P3`), Evidence Tag & Path, HCI Principle & Persona Impact, Concrete Recommendation, Effort (`S/M/L`)**.
6. **Target IA & Unified Authoring Blueprint** (ASCII layout/zone map unifying the 3 editors into one progressive-disclosure authoring experience, resolving sidebar/toolbar/collections duplication, and defining clear boundaries across `/prompts`, `/settings/prompt`, `/chat`, `/skills`, `/characters`, and `/evaluations`).
7. **Phased Incremental Roadmap** (**Horizon 0** Quick Wins—promote `Use in chat`, retire `/prompt-studio` nav duplicate, fix shortcuts modal & filter/collection naming, wire `PromptDiff` into Version History → **Horizon 1** Unified Editor + `PromptAssist` in `/prompts` + Clean Collections/Mobile Parity → **Horizon 2** Reconciling `Prompts_DB` vs `PromptStudioDatabase` Mental Model, Server FTS & Cross-Ecosystem Prompt Hub).
8. **Open Product Decisions for the Owner** (3–6 crisp trade-offs with recommended defaults and rationale—including whether `/prompts` needs a dedicated IA/ecosystem-boundary ADR).
