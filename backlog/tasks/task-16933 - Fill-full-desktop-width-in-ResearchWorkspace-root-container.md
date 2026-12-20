---
id: TASK-16933
title: Fill full desktop width in ResearchWorkspace root container
status: Done
labels:
- ui
- research-workspace
- bugfix
dependencies:
- TASK-16055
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
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added w-full min-w-0 flex-1 to ResearchWorkspace root, skeleton, and error fallback containers in apps/packages/ui/src/components/Option/ResearchWorkspace/index.tsx so /research-workspace fills 100% of option-research-workspace.tsx's horizontal flex wrapper on desktop (eliminating ~286px right-edge dead space at 1440x900). Added 2 regression tests in ResearchWorkspace.desktop-layout.test.tsx. Verification: Vitest 3/3 files (63/63 tests) passed, 0 TS errors in touched files, check_backlog_task_ids.py and test_backlog_task_format_ratchet.py (4/4) passed.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
