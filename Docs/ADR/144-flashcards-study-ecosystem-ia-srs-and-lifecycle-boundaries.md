# ADR-144: Flashcards & Study Ecosystem IA, Focus Review Mode, Atomic SRS Undo, FSRS-6 Telemetry Parity, Workspace Visibility, and Lifecycle Boundaries

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (product decisions 1–5)
**Related task:** TASK-16067
**Related spec/plan:** `IMPLEMENTATION_PLAN_flashcards_ux_remediation.md`, `Docs/Design/Flashcards.md`

## Decision

Establish `/flashcards` around a 4-tab primary Information Architecture (**`Study` | `Library` | `Create` | `Transfer`**) with mutually exclusive **Study Home** and distraction-free **Active Review Focus Mode** chrome rules; default workspace visibility on `/flashcards` to **`Scope: All`** (Personal + Workspace decks clearly badged with a 1-click scope filter); implement atomic single-step server-side review undo, manual Suspend/Unsuspend/Bury + leech recovery, FSRS-6 telemetry exposure (`stability`, `difficulty`, `retrievability`) with leech auto-suspend and `enable_fuzz` parity, and missing lifecycle UIs (Deck Delete, Study Packs library/jobs/regenerate, Source Review Plans manager, and multi-user-scoped Deck Sharing); align Flashcards AI Generation and Study Packs with ADR-083 BYOK quota exemption; and unify cross-route boundaries across `/flashcards`, `/quiz`, `/notes`, `/media`, `/research-workspace`, `/document-workspace`, and the extension sidepanel (aligned with ADR-007 and ADR-098).

## Context

An independent HCI/UX and backend-to-UI audit of `/flashcards` and its surrounding study surfaces (`TASK-16067`) identified structural defects across daily study focus, tab identity, SRS trustworthiness, workspace visibility, backend-to-UI lifecycles, and cross-route cohesion:

- **Study focus & chrome overload:** `FlashcardsStudyFrame` rendered five inert `<nav>` mode pills stacked directly above identical AntD `<Tabs>`. Inside `ReviewTab`, `SourceReviewDuePanel`, `ReviewAnalyticsSummary` (UTC notice + 5 KPIs + up to 8 deck progress bars), and `RecentStudySessions` remained permanently mounted during active recall, pushing the flashcard below the fold on laptops and mobile. On landing, `DeckStudyDashboard` and `ReviewAnalyticsSummary` duplicated per-deck counts and bars back-to-back, while `DeckStudyDashboard` excluded `learning` cards from `readyCount`, falsely disabling `"Review"` on active learning decks.
- **Misnamed IA & fragmented creation:** AI Generation, Study Packs, and Image Occlusion lived under `"Import / Export"` (defaulting to `"Create cards"`), while toggling `Segmented` tasks left inactive section headings and the `Import/export summary` card stranded on screen. Card authoring was split across 10 mechanisms (15+ triggers) and 4 inconsistent deck-creation forms with no standalone `"New deck"` or `"Delete deck"` action.
- **SRS trustworthiness & lifecycle gaps:** `"Re-rate last card"` (`Ctrl/Cmd+Z`) had no server rollback and instead submitted a second `POST /review` on top of mutated card state—double-mutating intervals/lapses and inflating session/daily counters. Suspended leeches could only be recovered by history-wiping `reset-scheduling`; manual Suspend/Unsuspend/Bury and `due_status=suspended` filtering did not exist; FSRS `stability`/`difficulty`/`retrievability` were stripped by Pydantic while `scheduler_fsrs.py` ran a simplified heuristic ignoring `enable_fuzz` and `leech_threshold`. `ManageTab`'s `"Trash"` was a volatile 30s RAM timer that silently dropped deletions on unmount.
- **Workspace blind spots & ecosystem silos:** Research Workspace defaults `study_materials_policy: "workspace"`, yet `/flashcards` `Study` hid all workspace decks with no toggle, `ManageTab` hid `"Show workspace decks"` whenever global count was 0 (catch-22 deadlock), and `StudioPane` omitted `workspace_id` when listing its own decks while providing no `"Study in Flashcards"` link. Meanwhile, `sidepanel-flashcards.tsx` ran a plain-text parallel reviewer breaking Image Occlusion markdown (alongside a divergent 64-line stub in `apps/tldw-frontend/extension/`), `/document-workspace` ran a disconnected IndexedDB quiz loop, and `/flashcards` → `/quiz` dropped `deckName`.
- **Missing lifecycle UIs & BYOK gap:** Backend routes for `DELETE /decks/{id}`, `GET/PUT/DELETE /decks/{id}/shares`, `GET /study-packs/jobs`, `GET /study-packs/{id}`, `POST /study-packs/{id}/regenerate`, `GET /source-review-plans`, `DELETE /source-review-plans/{id}`, and `claims_verification_provider/model` overrides were unexposed or orphaned in UI. Unlike Study Assistant (`study_assistant_own_key`), Flashcards Generate and Study Pack generation spent operator credits rather than resolving user BYOK keys per ADR-083.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep the 5-tab layout (`Study \| Manage \| Import / Export \| Templates \| Scheduler`) with minor copy tweaks | Leaves AI Generation, Study Packs, and Image Occlusion trapped under `"Import / Export"` and leaves Study Packs jobs / Source Review Plans with no discoverable lifecycle home. |
| Append-only compensating review rows for review undo | Preserves spurious lapse/session inflation and complicates analytics retention/lapse math; atomic single-step rollback matches Anki/FSRS mental models cleanly. |
| Expose a separate `fsrs_version` deck setting on top of the reference FSRS-6 scheduler | Because `scheduler_fsrs.py` already runs the reference FSRS-6 engine for all FSRS decks, a deck-level `fsrs_version` selector would be a misleading no-op; exposing read-only FSRS-6 telemetry (`stability`, `difficulty`, `retrievability`, `fsrs_version`) plus `leech_threshold` and `enable_fuzz` keeps scheduler settings honest. |
| Keep workspace decks hidden on `/flashcards` behind an opt-in toggle | Perpetuates the `"I generated cards in Research Workspace and they vanished"` failure mode and splits a learner's daily SRS habit across silos. |
| Ship full Deck Sharing UI unconditionally in single-user mode | Adds irrelevant multi-user RBAC chrome for local/single-user self-hosters; gating sharing controls to multi-user deployments keeps single-user UX calm. |

## Consequences

1. **4-Tab Primary IA & Legacy Compatibility:** `/flashcards` adopts **`Study` | `Library` | `Create` | `Transfer`** (`review`, `cards`, `create`, `importExport` internal keys, preserving URL query aliases `?tab=review|study|cards|manage|create|importExport|transfer|templates|scheduler`). `FlashcardsStudyFrame` removes the inert `<nav>` pill strip; `Study` separates **Study Home** (compact 1-row KPIs, unified deck list with `due + new + learning` readiness, collapsible Source Reviews & Recent Sessions) from distraction-free **Active Review Focus Mode** (hiding outer chrome, analytics, source reviews, and footer sessions during active recall, moving Study Assistant to a slide-over drawer, and using a 2×2 sticky rating dock on mobile).
2. **Unified Workspace Visibility (`Scope: All` Default):** `/flashcards` defaults to `Scope: All` (`include_workspace_items=true`) across `Study`, `Library`, `Scheduler`, and `Transfer`, displaying a `[Workspace]` badge on workspace-owned decks and a persistent `All | Personal | Workspace` filter that is never unmounted in empty states. `StudioPane` lists workspace decks with `workspace_id` and provides a direct `"Study in Flashcards"` handoff.
3. **Atomic Single-Step Review Undo:** `flashcard_reviews` persists `pre_review_state_json` (SQLite + PostgreSQL parity per ADR-020). `POST /api/v1/flashcards/{card_uuid}/undo-last-review` atomically restores the card's pre-review scheduling state, decrements the associated `flashcard_review_sessions` counters (`cards_reviewed`, `correct_count`), and soft-deletes the undone review row (`deleted=1`).
4. **SRS Triage & Versioned FSRS:**
   - Add manual `POST /api/v1/flashcards/{card_uuid}/state` (actions: `suspend`, `unsuspend`, `bury`, `unbury`) and `due_status=suspended` filtering so leeches and manual suspensions can be inspected and unsuspended without wiping scheduling history.
   - Add `POST /api/v1/flashcards/{card_uuid}/restore` (and `include_deleted` listing) so `Library → Trash` is server-backed across reloads/navigations rather than a volatile 30s RAM timer.
   - Expose FSRS-6 telemetry (`stability`, `difficulty`, `retrievability`, and read-only `fsrs_version`) on `Flashcard` & `FlashcardReviewResponse`, and add leech auto-suspend (`leech_threshold`) and `enable_fuzz` parity to FSRS.
5. **Complete Lifecycle Homes & BYOK Parity:**
   - Wire `DELETE /decks/{id}` in UI, expose Study Packs library/jobs/regenerate (`GET /study-packs`, `DELETE /study-packs/{pack_id}`, `GET /study-packs/jobs`, `GET /study-packs/{pack_id}`, `POST /study-packs/{pack_id}/regenerate`), and expose Source Review Plans list/delete (`GET /source-review-plans`, `DELETE /source-review-plans/{plan_id}`) under `Library`.
   - Gate Deck Sharing UI (`GET/PUT/DELETE /decks/{id}/shares`, `visibility`, `shared_with_user_id` on `GET /decks`) to multi-user deployments (Horizon 2).
   - Align `POST /api/v1/flashcards/generate` and Study Pack generation workers with ADR-083 BYOK resolution (`resolve_byok_credentials` / user-owned provider keys exempt from per-user LLM quotas while preserving ADR-080 ChaCha checkout ownership and ADR-003 Jobs execution).
6. **Cross-Route Ecosystem & Visual/A11y Compliance:**
   - Reuse Mechanism A (`useFlashcardsGenerateTransfer` / `useStudyPackTransfer`) across `/notes`, `/media`, `/document-workspace` (`TextSelectionPopover` with page/CFI locators), and extension sidepanel; unify `/notes` and `/media` under a consistent `"Study ▾"` menu; pass `deckName` on `/flashcards` ↔ `/quiz` handoffs.
   - Remove the divergent `apps/tldw-frontend/extension/routes/sidepanel-flashcards.tsx` stub and share `MarkdownWithBoundary` + `useFlashcardReviewRun` review rendering in `apps/packages/ui/src/routes/sidepanel-flashcards.tsx`.
   - Enforce WCAG 2.1 AA contrast (`DESIGN.md` tokens, ADR-098), 44px mobile touch targets, viewport-clamped drawers (`min(100vw, 520px)`), modal confirmations replacing all `window.confirm()`, focus management + polite `aria-live` on card flip/advance, and modifier-safe keyboard shortcuts.

## Follow-up

- `TASK-16067` tracks Horizons 0–2 implementation, backend SQLite/PostgreSQL parity tests, frontend Vitest suites, TypeScript checks, and Bandit touched-scope verification.
- Related governing decisions: [ADR-003](003-jobs-vs-scheduler-default.md), [ADR-007](007-research-workspace-canonical-first-slice-shell.md), [ADR-020](020-db-management-per-user-paths-and-content-backend.md), [ADR-080](080-chacha-postgres-checkouts-owned-by-entry-points.md), [ADR-083](083-llm-quotas-skip-calls-on-the-users-own-key.md), [ADR-098](098-advisory-ui-design-drift-reporting.md).
