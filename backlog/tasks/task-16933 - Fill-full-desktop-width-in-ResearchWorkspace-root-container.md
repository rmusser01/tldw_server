---
id: TASK-16933
title: Fill full desktop width in ResearchWorkspace root container
status: Done
labels:
- ui
- research-workspace
- bugfix
dependencies:
- TASK-16066
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Post-merge UAT on origin/dev found ~286px of empty right-edge margin at 1440x900 because ResearchWorkspace root containers rendered inside option-research-workspace.tsx's horizontal flex wrapper omit w-full min-w-0 flex-1. ADR assessment: no new ADR required; governed by existing ADR-007 and ADR-145.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ResearchWorkspace main shell, loading skeleton, error fallback, and SharedResearchWorkspace root containers fill full width (w-full min-w-0 flex-1) inside the route flex wrapper
- [x] #2 Add regression test in ResearchWorkspace.desktop-layout.test.tsx verifying root container width classes
- [x] #3 Vitest, TypeScript typecheck, and Backlog ID/format checks pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #5929 follows the Workspace audit in TASK-16066. TASK-16055 tracks an unrelated CATS harness. Three shared-state assertions failed before the follow-up. All 95 Vitest cases across six files passed after it. A Chromium flex harness with the actual route and surface classes at 390, 1024, 1440 and 1920 px measured 1154 px before and 1440 px after on the local shell at 1440. The shared states filled the same widths before and after. Full typecheck output is byte-identical to dev (69 errors outside Research Workspace). ESLint has the same five warnings and no errors in the four TSX files. The requester allowed these existing findings. Bandit found no Python issues in the TSX-only scope. Task format and IDs passed. ADR-007 and ADR-145 still govern. No documentation change is needed for restoring the existing layout.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The local Research Workspace shell, skeleton and error fallback fill the horizontal route. The shared workspace loading, unavailable and loaded states now use the same width, minimum width and flex classes. Desktop and shared responsive tests guard these states.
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
