---
id: TASK-16956
title: "Remediate Watchlists UX and backend parity \u2014 Horizon 2 (Unified Monitor\
  \ Drawer, Ecosystem Parity, Virtualization, Monolith Split)"
status: Done
labels:
- watchlists
- ux-audit
- webui
- backend
- horizon-2
dependencies:
- TASK-16955
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Horizon 2 remediation from the 2026-12-21 /watchlists UX, HCI, Accessibility, Technical Quality, and Backend-to-UI Parity audit. Covers Unified Monitor Drawer editor, tri-state require_include, Source/Schedule/Scope/Preview/BulkImport/Runs authoring polish (D-05, D-06), Output soft-delete + undo, /jobs/{id}/runs?status=, scoped OPML export, transactional monitor pause/restore on watchlist delete, Detach vs Delete everywhere, /notifications preference alignment, Templates Assign format alignment, Admin label cleanup, dead service wrapper pruning (E-03, F-02, F-04, F-05), ItemsTab virtualization + DOMPurify memoization + lazy images + dvh + searchable comboboxes (G-04), top-4 monolith decomposition into strict-TS modules (G-05, ADR-325), and final OpenAPI sync + Impeccable re-critique + full-stack UAT.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 H2.2 Backend parity: DELETE /watchlists/outputs/{id} (origin-checked soft-delete + undo), status param on GET /jobs/{id}/runs, watchlist_id param on GET /sources/export, transactional monitor pause/restore on watchlist delete; plus Frontend Detach vs Delete, /notifications toast poller prefs, Templates Assign format alignment, Admin label cleanup, and dead wrapper pruning
- [x] #2 H2.1 Unified Monitor Drawer (880px), tri-state require_include Segmented hydrated from /settings, SourceFormModal reorder + 422 mapping, SchedulePicker Quick Examples auto-apply + unapplied cron warning, ScopeSelector Union/OR + resolved feed count + paused warnings, JobPreviewModal pill denominators, SourcesBulkImport folders + 200 cap banner + bounded PATCH concurrency, RunsTab queued-stall detection + accurate briefing badge
- [x] #3 H2.3 Virtualize ItemsTab with @tanstack/react-virtual, memoize per-item DOMPurify, lazy/async/localized img tags, replace vh with dvh + adopt buildWatchlistsModalChrome in WatchlistSetupWizard, searchable debounced comboboxes with Showing X of Y banners
- [x] #4 H2.4 Decompose top-4 monoliths (ItemsTab, JobFormModal, WatchlistsPlaygroundPage, AlertsTab) into focused strict:true-clean modules with React.memo row boundaries and pruned ESLint suppressions
- [x] #5 H2.5 Regenerate @tldw/api-types, pass all backend/frontend CI/Bandit/i18n/strict-TS ratchets, run full-stack live Light/Dark multi-viewport UAT, and re-run Impeccable critique confirming measurable improvement over 21/40 baseline
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: No new ADR required. Operates within Accepted ADR-141, ADR-109, ADR-116, ADR-143, ADR-307, ADR-342, ADR-069, ADR-324, and ADR-325 under locked owner decisions A1-A4.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Horizon 2 Watchlists UX & Backend Parity remediation across H2.1-H2.5. Shipped backend output soft-delete/restore, /jobs/{id}/runs?status= filtering, watchlist-scoped OPML export, transactional monitor pause/restore on watchlist delete, /settings require_include_default, and preview_job NetworkError resilience. Shipped Unified Monitor Drawer (880px), tri-state require_include, Source/Schedule/Scope/Preview/BulkImport/Runs authoring polish, theme-aware useAntdModal confirmations, ItemsTab virtualization + memoized DOMPurify lazy/alt image enhancer + dvh viewport discipline + searchable comboboxes, and decomposed ItemsTab, JobFormModal, WatchlistsPlaygroundPage, and AlertsTab (-2,803 LOC) into 15 strict:true modules. Regenerated OpenAPI types (2,399 client paths verified), synced all 18 locales (221 locale/copy/token contract tests), passed 174 frontend Vitest files (1,427 tests), 137 backend Watchlists/CI pytest tests, tsc --noEmit (0 errors), ADR-325 strict TS ratchet (15/15 files), full packages/ui ESLint with pruned suppressions (0 errors), static_lint_suite (117/117), Bandit -ll (0 Medium/High), full-stack live multi-viewport Light/Dark UAT (0px overflow, 0 console errors), and post-remediation Impeccable dual-agent re-critique (Nielsen 29/40 vs 21/40 baseline, Impeccable Craft 14/20 vs 10/20 baseline, 0 P0 remaining). Known skip: out-of-workspace impeccable detect CLI binary blocked by sandbox (replaced with full deterministic mechanical audit: 0 violations across all 145 Watchlists source files).
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
