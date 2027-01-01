---
id: TASK-16133
title: Fix Watchlists UAT dark-mode AntD context split, Drawer width warnings, Command
  Palette Escape, and Starter Lists Discovery handoff
status: Done
labels:
- watchlists
- ui
- a11y
- antd
dependencies:
- TASK-16130
- TASK-16131
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address findings surfaced during live UAT of PR #4417: deduplicate antd module instance in apps/tldw-frontend/next.config.mjs so AppProviders ConfigProvider and AntdApp share React context with packages/ui (fixing dark-mode contrast on dashed buttons, radio buttons, trees, and popovers plus the static notification warning), complete tailwind-shared.css AntD theme bridge rules for dashed buttons, unselected radio buttons, and trees, replace remaining deprecated Drawer width props in Watchlists with size, handle Escape key in WatchlistsCommandPalette, and add direct Discover with AI handoff inside StarterListsBrowser.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 next.config.mjs aliases antd to a single module instance across tldw-frontend and packages/ui; dark-mode buttons, radio buttons, trees, and popovers render with proper contrast and zero static AntD notification warnings
- [x] #2 All Watchlists Drawer usages use size instead of deprecated width, guarded by unit test
- [x] #3 WatchlistsCommandPalette closes on Escape key with unit test coverage
- [x] #4 StarterListsBrowser exposes Discover with AI handoff in catalog footer and empty-search state when onOpenDiscoveryChat is provided
- [x] #5 Unit tests, TypeScript check, and live browser UAT pass with zero regressions
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Root cause of dark-mode contrast defects and static AntD notification warning was two Bun peer-hash copies of antd@6.2.1 loaded across apps/tldw-frontend and apps/packages/ui, splitting ConfigProvider and AntdApp React contexts. Added antd alias in apps/tldw-frontend/next.config.mjs (webpack + turbopack) and completed tailwind-shared.css AntD bridge rules for dashed buttons, unselected radio buttons, and trees.
Replaced deprecated AntD v6 Drawer width props with size in SourceSeenDrawer.tsx and ReportBuilderDrawer.tsx, expanded WatchlistsPlaygroundPage.drawer-prop-guard.test.ts to cover all 8 Watchlists Drawer files, handled Escape in WatchlistsCommandPalette.tsx, and added direct Discover more with AI handoff buttons in StarterListsBrowser.tsx (catalog footer and empty-search state).
Verification: 186/186 Watchlists Vitest tests passed (13 files), 8/8 next-config-dev-watch-guard.test.ts tests passed, tailwind-shared.css parsed cleanly with PostCSS (155 rules), 0 Watchlists TypeScript errors, live dark-mode browser re-UAT passed with 0 console errors / 0 HTTP >= 400 / single antd@6.2.1+7dededb25e9886c2 bundle root verified. Bandit N/A (frontend TS/CSS/MJS changes only; no Python files modified). ADR assessment: No ADR required — bugfix/config deduplication aligning with existing UI theme and AntD v6 conventions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed all Watchlists UAT dark-mode contrast, AntD context-split, Drawer v6 deprecation, Command Palette Escape, and Starter Lists Discovery handoff issues on PR #4417 (https://github.com/rmusser01/tldw_server/pull/4417). Verified via unit tests (186 Watchlists + 8 Next config), TypeScript check, PostCSS parse, and live dark-mode browser re-UAT.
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
