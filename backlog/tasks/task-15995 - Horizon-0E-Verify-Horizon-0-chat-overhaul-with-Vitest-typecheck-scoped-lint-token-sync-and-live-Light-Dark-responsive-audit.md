---
id: TASK-15995
title: 'Horizon 0E: Verify Horizon 0 /chat overhaul with Vitest, typecheck, scoped
  lint, token sync, and live Light/Dark responsive audit'
status: Done
labels:
- webui
- chat
- qa
dependencies:
- TASK-15991
- TASK-15992
- TASK-15993
- TASK-15994
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Run full targeted Vitest suites (WebUI, shared Playground, Extension Sidepanel), TypeScript typecheck, scoped ESLint, backlog normalize check, and live browser re-audit across Desktop (1440x900), Compact (1024x768), and Mobile (390x844) in both Dark and Light themes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All targeted Vitest suites, TypeScript typecheck, scoped ESLint, and backlog format checks pass
- [x] #2 Live browser re-audit verifies Dark & Light themes, offline Header/Sidebar access, 1024px non-overlapping rails, and 390x844 Composer/sheet fit
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified Horizon 0 (/chat overhaul across Batches 0A-0D): tsc --noEmit (0 errors), scoped ESLint across all 38 touched apps/tldw-frontend and apps/packages/ui files (0 errors), backlog-py task normalize --check on TASK-15990..TASK-15995 (0 issues), Vitest suites green across apps/tldw-frontend (7/7 suites, 180/180 tests), Extension Sidepanel regression suite (62/62 suites, 606/606 tests), Batch 0A-0D unit/guard suites (4/4 final suites 75/75 tests, 15/15 Batch 0D, 36/36 AntD contrast, 3/3 semantic token guard). Live browser verification against isolated dev server (http://127.0.0.1:3037/chat, stopped and .next-live-tier-h0-verify removed afterward) passed across Desktop 1440x900 (Dark + Light, including offline theme switching and dark/light Message view dropdown contrast), Compact Laptop 1024x768 (full mutual exclusion across ChatSidebar, Context, and Runtime rails yielding 676-764px center width and 141.8px Select a model button with zero overlap), and Mobile 390x844 (non-Focus default, zero horizontal overflow, Composer inside 844px, absolute overlay sheets with Escape dismissal and focus return). Noted known workspace quirk: pre-existing pnpm/bun dual-React conflict in HistorySelectionReview tests when invoked from apps/packages/ui. Bandit skipped (TypeScript/CSS/Markdown changes only).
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
