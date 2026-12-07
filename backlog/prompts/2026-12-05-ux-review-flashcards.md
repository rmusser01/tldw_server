# Senior HCI/UX Consultant Review: WebUI `/flashcards` Page (SRS Study Focus, Deck & Card Management, AI Generation, Study Packs & Study Ecosystem)

## Role & Posture

Act as a **Senior / Staff HCI & UX Design Consultant** hired to conduct an independent, candid UI/UX audit and strategic design review of the WebUI's `/flashcards` page (plus its relationship with `/quiz`, `/notes`, `/media`, `/research-workspace`, and the extension sidepanel flashcards view).

- **Be direct, concrete, and evidence-backed.** Critique real study-flow distractions, duplicate chrome, misnamed tabs, buried lifecycles, SRS UX flaws, and cross-route study silos.
- **Read-only consultation:** Do **not** modify any repository files, create branches, or implement fixes during this review. Your deliverable is a consultant-grade audit report, target IA & spatial blueprint, and phased UX roadmap.
- **Evaluate `/flashcards` as it exists TODAY:** Note that `Docs/Design/Flashcards.md` (which still describes 3 tabs: `Study / Manage / Transfer`) has drifted behind the live 5-tab implementation (`Study / Manage / Import-Export / Templates / Scheduler`). Ground every judgment in live UI and current source code.

---

## Product Direction & Strategic Context

1. **Product role of `/flashcards`:** `/flashcards` is `tldw_server`'s spaced-repetition (SRS) learning engine supporting SM-2+ and FSRS scheduling, Basic / Reverse / Cloze / Image Occlusion cards, AI generation & multi-section Study Packs from Notes/Media/Chat, structured Q&A and Anki `.apkg`/CSV/JSON import-export, card-level AI Study Assistant (with voice/fact-check), Source Review Plans, and adaptive Study Suggestions.
2. **Core UX tension you must evaluate:**
   - Spaced repetition lives or dies on **low-friction daily habit & distraction-free recall focus** (benchmarking against Anki, Mochi, RemNote, Quizlet, and Orbit/Readwise daily review).
   - Today, `/flashcards` packs a Study Dashboard, UTC analytics KPIs, Source Review Plans, active SRS review, Study Assistant, Recent Sessions, Study Suggestions, a 3,000-LOC card manager (3 densities + Trash + bulk tools), an `"Import / Export"` tab that actually defaults to AI Creation / Study Packs / Image Occlusion, Templates, and Scheduler tuning into one heavily chromed shell—while workspace-generated decks from `/research-workspace` are invisible in the `Study` tab and key lifecycle actions (delete deck, manage/delete Study Packs & Source Review Plans, suspend/unsuspend leeches, true undo) are missing or broken.
   - **Your central job as consultant:** Evaluate `/flashcards` for both **daily learner flow** and **power-SRS mastery**, and design an IA that separates calm study focus from deck/pack authoring and unifies the cross-page study loop.

---

## Grounding & Required Reading (Before Forming Judgments)

Inspect the repository's actual current implementation and governing docs:

### 1. Codebase Entry Points (`/flashcards` & Study Ecosystem)
- Entry points:
  - `apps/tldw-frontend/pages/flashcards.tsx` → `apps/packages/ui/src/routes/option-flashcards.tsx`
  - Extension sidepanel sibling: `apps/packages/ui/src/routes/sidepanel-flashcards.tsx` (1,493 LOC)
- Core Workspace & 5 Tabs (`apps/packages/ui/src/components/Flashcards/`):
  - `FlashcardsWorkspace.tsx` (`FlashcardsStudyFrame`, static `<nav>` mode pills)
  - `FlashcardsManager.tsx` (5-tab `<Tabs>`, `"Test with Quiz"` CTA, deep links/handoffs)
  - `tabs/ReviewTab.tsx` (2,069 LOC — topbar, `SourceReviewDuePanel`, `DeckStudyDashboard`, `ReviewAnalyticsSummary`, `ReviewProgress`, active card, `FlashcardStudyAssistantPanel`, `StudySuggestionsPanel`, `RecentStudySessions`, `StudyPackCardBrowser`)
  - `tabs/ManageTab.tsx` (3,038 LOC — Cards/Trash, Compact/Expanded/Doc views, bulk ops, `FlashcardCreateDrawer`, `FlashcardEditDrawer`)
  - `tabs/ImportExportTab.tsx` (`StudyPackPanel`/`StudyPackCreateDrawer`, `GeneratePanel`, `ImageOcclusionTransferPanel`/`ImageOcclusionPanel`, `ImportPanel`, `ExportPanel`)
  - `tabs/TemplatesTab.tsx`, `tabs/SchedulerTab.tsx`
  - `components/KeyboardShortcutsModal.tsx`, `SourceReviewPlanDrawer.tsx`, `DeckSchedulerSettingsEditor.tsx`
- Cross-Page Handoffs & Overlapping Study Surfaces:
  - `apps/packages/ui/src/services/tldw/` (`flashcards-generate-handoff.ts`, `flashcards-generate-transfer.ts`, `quiz-flashcards-handoff.ts`, `study-pack-handoff.ts`)
  - `apps/packages/ui/src/components/StudySuggestions/StudySuggestionsPanel.tsx`
  - Overlapping routes: `/quiz` (`apps/tldw-frontend/pages/quiz.tsx`), `/notes` (`NotesStudioView` + header study actions), `/media` (`Create study pack` / `Generate flashcards`), `/research-workspace` (`StudioPane` workspace-scoped flashcard decks), `/document-workspace` (embedded quiz panel)

### 2. Design Docs, ADRs & Backend Endpoints
- `DESIGN.md`, `Docs/Design/Flashcards.md` (note 3-tab drift), `Docs/Design/study-assistant-service-prompts.md`
- Recent feature specs:
  - `Docs/superpowers/specs/2026-04-02-study-packs-srs-design.md`, `2026-04-05-study-suggestions-engine-design.md`, `2026-04-15-flashcards-authoring-templates-review-orientation-design.md`, `2026-07-08-planned-flashcard-generation-controls-design.md`
- Governing ADRs (note: no dedicated Flashcards IA ADR exists yet):
  - `Docs/ADR/003-jobs-vs-scheduler-default.md`, `007-research-workspace-canonical-first-slice-shell.md`, `020-db-management-per-user-paths-and-content-backend.md`, `080-chacha-postgres-checkouts-owned-by-entry-points.md`, `083-llm-quotas-skip-calls-on-the-users-own-key.md`, `098-advisory-ui-design-drift-reporting.md`
- Backend endpoints (for Backend-to-UI gap audit):
  - `tldw_Server_API/app/api/v1/endpoints/flashcards.py`, `tldw_Server_API/app/api/v1/schemas/flashcards.py`, `study_packs.py`
  - `tldw_Server_API/app/core/Flashcards/` (`scheduler_sm2.py`, `scheduler_fsrs.py`, `apkg_importer.py`, `source_review.py`, `study_assistant.py`)

---

## Inspection Methodology & Evidence Discipline

1. **Combine live visual/interactive inspection with code inspection** whenever browser tooling and a local dev/preview server are available:
   - Inspect `/flashcards` across **Desktop (`1440×900`)**, **Compact Laptop (`1024×768`)**, and **Mobile (`390×844`)** in **Light** and **Dark** themes.
   - Exercise: landing on `Study` with due cards vs zero cards → starting an active review session (flip, rate `1–4`, `"Why these ratings?"`, `"Re-rate last card"`, `"Need help?"` Study Assistant + voice/TTS, `E` edit, `Browse cards` chapter browser) → `Manage` (Compact/Expanded/Doc views, Trash undo, Create drawer + templates + images, bulk move/tag/delete) → `Import / Export` (switching `Create cards | Import file | Export backup`, Study Pack drawer, Generate panel, Image Occlusion canvas, `.apkg`/CSV import) → `Templates` → `Scheduler` (SM-2+ vs FSRS, copy/reset/conflict) → keyboard-only review & management (`Space`, `1–4`, `E`, `Cmd/Ctrl+Z`, `j/k`, `Enter`, `?`).
   - If browser automation or a live backend is unavailable, state that explicitly upfront and ground all findings in verified code/captures (`apps/tldw-frontend/ux-audit-v3/screenshots/flashcards_*.png`)—never fabricate live UI observations.
   - Clean up any temporary dev server you start.
2. **Tag every finding's evidence provenance:**
   - `[Observed live]` | `[Verified in code]` (cite file & symbol) | `[Backend-UI gap]` | `[Hypothesis]`

---

## Evaluation Dimensions

Evaluate `/flashcards` through **five user lenses**—(1) Daily learner doing a 10-minute review streak, (2) Student turning Notes/PDFs/Media into Study Packs & Cloze/Occlusion cards, (3) Power Anki/FSRS user migrating `.apkg` decks and tuning schedules/leeches, (4) Researcher using `/research-workspace` + `/quiz` + `/flashcards` together, and (5) Keyboard-only, screen-reader, and mobile learner:

1. **Study Focus vs. Chrome & Widget Overload (`ReviewTab` + `FlashcardsStudyFrame`)**
   - Audit the vertical stack above the active card: static non-clickable `<nav>` mode pills stacked directly above identical AntD `<Tabs>` → `flashcards-review-topbar` → `SourceReviewDuePanel` → permanently mounted `ReviewAnalyticsSummary` (UTC notice + 5 KPIs + 8 deck progress bars) → `ReviewProgress` → active card.
   - Inspect the idle/landing state where `DeckStudyDashboard` and `ReviewAnalyticsSummary` duplicate per-deck counts/bars back-to-back (and check `readyCount = due + new` excluding `learning`), plus `"End Session"` copy, eager `useFlashcardAssistantQuery` fetches, and raw `<a href>` source links.
2. **IA Clarity, Tab Identity & Fragmented Creation/Browsing**
   - Audit the 5-tab structure (`Study | Manage | Import / Export | Templates | Scheduler`): why do AI Generation, Study Packs, and Image Occlusion live under `"Import / Export"`, and why do inactive-task headings/cards stay stranded when toggling `Segmented` tasks inside `ImportExportTab.tsx`?
   - Audit the **5 separate card-creation entry points** and **3 card-browsing modes** (`Manage` Compact/Expanded, `Manage` Doc view, `Study` `StudyPackCardBrowser`)—is the mental model clear?
3. **SRS Trustworthiness, Scheduling & Card Lifecycle Ergonomics**
   - Evaluate FSRS vs SM-2+ clarity: rating scale (`0/2/3/5` mapped to 4 buttons while help copy still says `"SM-2 values"` on FSRS decks), `"Re-rate last card"` stacking on mutated server state instead of true undo, missing **Suspend / Unsuspend / Bury** controls & leech filter (forcing history-wiping `reset-scheduling` to recover auto-suspended leeches!), and FSRS `stability/difficulty/retrievability` invisibility.
   - Evaluate Study Assistant (`Explain` / `Mnemonic` / `Follow-up` / `Fact-check me` with voice) and Image Occlusion canvas authoring ergonomics (including mobile/touch).
4. **Missing Lifecycle Homes (Backend-to-UI Gaps)**
   - Audit major backend capabilities with no UI home: **Deck deletion** (`DELETE /decks/{id}`), **Deck visibility & sharing** (`private/team/org/public`, per-user roles), **Study Pack history/job monitoring/regeneration** (`GET /study-packs/jobs`, unused `useRegenerateStudyPackMutation`), **Source Review Plans list & deletion** (unused `useSourceReviewPlansQuery` / `useDeleteSourceReviewPlanMutation`), and Claims verification provider/model overrides in `GeneratePanel`.
5. **Cross-Route Study Ecosystem Cohesion**
   - Evaluate the study loop across `/flashcards`, `/quiz`, `/notes` (`Notes Studio` vs `Generate flashcards` vs `Create study pack`), `/media`, `/research-workspace` (**workspace-scoped decks are invisible on `/flashcards` `Study` tab with no toggle, and Studio has no link to `/flashcards`!**), and `sidepanel-flashcards.tsx` (plain-text parallel reviewer + two confusingly similar AI buttons).
6. **Visual Craft, Keyboard Flow, Accessibility & Mobile Ergonomics**
   - Alignment with `DESIGN.md`, light/dark contrast, native `window.confirm()` fallbacks in `FlashcardsManager`/`SchedulerTab`/`TemplatesTab`, `KeyboardShortcutsModal` omitting wired keys (`E`, `Delete/Backspace`), screen-reader announcements on card flip/rating, and mobile one-handed review ergonomics (`390px`).

---

## Required Deliverable Structure

1. **Inspection Provenance & Scope Matrix** (viewports, themes, tabs/modes, live vs code-only, tools, explicit limits).
2. **Executive Summary** (overall UX health for Daily Study vs Authoring vs Power SRS + **Top 5–7 Highest-Leverage Findings**).
3. **Heuristic & Cognitive Load Scorecard** (Nielsen's 10 Heuristics `0–4` table + Chrome Duplication & Tab-Identity Audit).
4. **Strengths Worth Protecting** (4–6 concrete strengths—e.g., private token handoffs, Doc-mode inline editing, FSRS+SM-2+ presets, Study Assistant with provenance, Study Pack chapter browsing, 30s Trash undo—that must not regress).
5. **Detailed Findings** (grouped by: *A. Study Focus & Chrome Bloat*, *B. IA, Tab Identity & Fragmented Creation*, *C. SRS Ergonomics & Lifecycle Gaps*, *D. Cross-Route Study Ecosystem*, *E. Backend-to-UI Gaps*, *F. Visual Craft, Keyboard, Mobile & Accessibility*) — each with **ID, Severity (`P0–P3`), Evidence Tag & Path, HCI Principle & Persona Impact, Concrete Recommendation, Effort (`S/M/L`)**.
6. **Target IA & Study-Mode Blueprint** (ASCII layout/zone map separating **Study Home / Dashboard** from distraction-free **Active Review Focus Mode**, cleanly reorganizing Authoring/Generate/Study Packs/Import-Export/Templates/Scheduler, and defining clear `/flashcards` ↔ `/quiz` ↔ `/research-workspace` ↔ `/notes` handoffs).
7. **Phased Incremental Roadmap** (**Horizon 0** Quick Wins—remove duplicate `<nav>` pills, fix stranded `ImportExportTab` headers, deduplicate dashboard/analytics, replace `window.confirm`, fix shortcut modal & FSRS copy → **Horizon 1** Focus Review Mode, Unified Create/Study Packs/Source-Review Management & Deck Delete → **Horizon 2** Leech/Suspend/Undo SRS Completeness, Workspace Deck Bridging & Deck Sharing).
8. **Open Product Decisions for the Owner** (3–6 crisp trade-offs with recommended defaults and rationale—including whether to formalize a Study Ecosystem IA ADR).
