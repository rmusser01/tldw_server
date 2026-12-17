---
id: TASK-16680
title: Make Chat tool output and recipe controls keyboard accessible (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Expanded Chat tools contain nested scrolling output. Recipe changes are silent, focus can drop at the serving limits, and the recipe controls are outside the scale guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Allow keyboard users to scroll named argument and result panes without adding tab stops for short output.
- [x] #2 Announce user-initiated serving changes once and retain keyboard focus at the limits.
- [x] #3 Cover recipe controls in the type and color checks and verify narrow tool output in both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the shared live announcer, semantic regions and existing control scale. Four initial failures covered missing named output panes, both serving limits and the Cooking mode radius. In apps/packages/ui, bunx vitest run --maxWorkers=2 ToolCallBlock RecipeCard recipe-card-ui LiveAnnouncer chat-notes-color-classes.guard passed 45 tests. Isolated Playwright Chromium mounted ToolCallBlock with the real recipe parser, i18next, shared announcer and synthetic tool results at 320 and 1280 px with both clients’ Tailwind configs. Verified Tab order, ArrowRight and PageDown scrolling, one serving announcement, retained focus, recipe expansion and narrow fit. Four axe scans found no serious or critical violations. Copy lint, scoped TS, shared hooks, strict TS, strict ratchet and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give overflowing Chat arguments and results named keyboard stops that update as the content resizes. Announce serving changes only on user action, retain focus at either limit and check the recipe controls in the shared scale guard.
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
