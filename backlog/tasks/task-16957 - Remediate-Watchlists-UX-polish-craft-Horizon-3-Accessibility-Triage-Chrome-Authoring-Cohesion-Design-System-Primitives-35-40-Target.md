---
id: TASK-16957
title: "Remediate Watchlists UX polish & craft \u2014 Horizon 3 (Accessibility, Triage\
  \ Chrome, Authoring Cohesion, Design-System Primitives, \u226535/40 Target)"
status: Done
labels:
- watchlists
- ux-audit
- webui
- horizon-3
dependencies:
- TASK-16956
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Horizon 3 follow-on polish from the post-H2 dual-agent Impeccable re-critique (baseline 29/40 Nielsen, 14/20 Craft, 0 P0, 3 P1, 2 P2) targeting ≥35/40 Nielsen and ≥17/20 Impeccable Craft. Covers portaled touch targets & ARIA widgets, entity-named table row actions, Updates triage de-clutter & ≤4 cognitive-load grouping, Monitor editor chrome reduction & setup/toolbar consolidation, Briefing & Health Popover clarity, canonical terminology & Badge primitive alignment across web and extension locales, plus full CI gates, live multi-viewport Light/Dark UAT, and independent dual-agent Impeccable verification.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 H3.1 Accessibility & portaled touch targets: shared watchlists-portal rootClassName + @media (pointer: coarse) 44px targets across all Drawers/Modals and buttons, entity-named icon-only row actions in JobsTab/RunsTab/OutputsTab/TemplatesTab, complete WAI-ARIA tablist in OutputPreviewDrawer, accessible RTL-safe menu in SourcesTab, focus-visible rings replacing focus:outline-none, and TrackedTopicsPanel contrast & raw-ID cleanup
- [x] #2 H3.2 Updates triage de-clutter: collapse ItemsTab middle-pane chrome into clean rows + Filters disclosure, streamline ItemsReaderPane primary vs secondary actions with shortcut hints, group ItemsSidebar Smart Feeds cleanly with distinct icons, and guard ItemsBulkBar mark-all-filtered at 0 unread
- [x] #3 H3.3 Authoring cohesion & Briefing clarity: slim JobFormModal/MonitorDeliveryStep stacked chrome, replace WatchlistSetupWizard dual primary buttons with Segmented switcher, consolidate SourcesTab toolbar and AlertsTab filters to ≤4 primary controls, inline zero-feed recovery across tabs, readable Health Popover counters, and LatestBriefing/OverviewTab copy & alert polish
- [x] #4 H3.4 Canonical terminology, design-system primitives & i18n parity: align Briefing/Feeds/Reports/Starter Packs across web + extension locales, replace remaining raw AntD Tag & native inputs with Badge/DS controls, align WatchlistsHeader vs AllWatchlists badge variants, migrate remaining Modal.confirm to useAntdModal, and sync all 18 locales
- [x] #5 H3.5 Verification: pass all frontend/backend Vitest/pytest/tsc/strict-TS/ESLint/i18n/backlog CI ratchets, full-stack live multi-viewport Light/Dark UAT (0px overflow, 0 console errors), and independent dual-agent Impeccable re-critique achieving ≥35/40 Nielsen
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. Operates inside Accepted ADR-141 (5-tab cadence IA + opt-in Flat tab bar), ADR-325 (strict:true new TS/TSX modules), ADR-006 (Bandit touched-scope gate), and ADR-059/ADR-084 (Backlog tracking) without changing backend routes, schemas, or durable architecture boundaries.
Renumbered from TASK-16955 to TASK-16957 after folding stacked Watchlists PRs #5953/#5952/#5950 into PR #5947 (H1 holds TASK-16955, H2 holds TASK-16956).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Watchlists UX Horizon 3 polish & craft remediation (PR 4 stacked on feat/watchlists-ux-remediation-h2). Achieved independent dual-agent Impeccable PASS across all 5 gates — Assessment A: 38/40 Nielsen, 19/20 Craft Floor, 0/8 Cognitive Load, 0 P0 / 0 P1; Assessment B: 37/40 Nielsen, 18/20 Craft Floor, 1/8 Cognitive Load, 0 P0 / 0 P1 (progression: Baseline 21/40 -> H2 29/40 -> H3 37-38/40, clearing the >=35/40 target). Key deliverables: 100% watchlists-portal coverage across 50 Drawers/Modals/confirm() calls (0 static Modal.confirm, guarded by WatchlistsPlaygroundPage.drawer-prop-guard.test.ts), non-distorting 44x44px coarse-pointer .ant-switch & .ant-switch-small hit areas + browser surfaces (:focus-visible, ::selection, caret-color, text-underline-offset), 22 entity-named desktop+mobile ARIA actions (incl. Pause/Play split), WAI-ARIA tablist (OutputPreviewDrawer) & role=menu widgets (SourcesTab, ItemsReaderPane), Updates 3-pane viewport height + 2-row toolbar + 4-control single-row reader header + 2-cluster ItemsBulkBar with 0-unread guard, JobFormModal/SourceFormModal/TemplateEditor dirty-exit guards (full 26-field monitor config snapshot + regression test), inline Edit Watchlist validation, Guide modal tour + reader shortcuts, desktop+mobile filtered empty states + inline isError/Retry across tabs, mapWatchlistsError sanitization, runtime crash fix in job-summaries.ts:199, and 0-drift web+extension locale parity across 18 web + 21 extension locale dirs. Verification: 170/170 Watchlists Vitest files (1,407/1,407 tests pass), tsc --noEmit (0 errors), strict TS ratchet pass, full packages/ui/src ESLint (0 errors), static_lint_suite.py (117/117), Backlog ID & format ratchets (4/4), and full-stack live multi-viewport Light/Dark UAT (1440x900, 1024x768, 390x844; 0px overflow, 0 console errors, 0 5xx). Bandit N/A: zero Python backend files modified in this PR.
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
