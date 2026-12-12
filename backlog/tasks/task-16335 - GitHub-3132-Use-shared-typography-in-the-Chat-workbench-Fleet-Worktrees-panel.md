---
id: TASK-16335
title: 'GitHub #3132: Use shared typography in the Chat workbench Fleet & Worktrees
  panel'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4677
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to Fleet & Worktrees in the Chat workbench. Keep spend, child runs, branch names, setup warnings, and diff previews readable in a narrow inspector.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared body and caption typography and compact control heights. Keep worktree diffs monospace.
- [x] #2 Long child labels, results, branch names, and setup warnings fit a narrow inspector. Long diff lines scroll inside the preview.
- [x] #3 Verify unpriced spend, action focus, and existing child and worktree controls with synthetic fixture data.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-140 governs fleet and worktree lifecycle and authority, and ADR-151 governs placement in the Chat workbench. The existing decisions cover this panel presentation update. Base 7afe0a73fc93d020aaea2fb8e8a35a0a94ef4442.
The Fleet & Worktrees panel uses the shared title and caption roles and 28 px actions, with 32 px Steer controls. Long labels, results, and setup warnings wrap in the inspector. Diff previews use 18 px monospace lines and scroll internally.

The Vitest regression and the 320 px Chrome fixture check reproduced the typography and overflow problems before the change. The workbench slot, Zone 4, and semantic token suites now pass (14 tests), along with scoped ESLint. Chrome fixture checks passed at 320 px and 640 px in light and dark themes and for the narrow empty state. The fixture verified contrast, layout, keyboard focus, the Unknown cost display, the two-step apply action, and child and worktree controls with mock handlers.

The UI type checker reports the same 32 diagnostics as the dev base. Bandit completed on the touched scope and reported zero Python lines. Patch checks passed for the shared test file changes in PRs #3071, #4640, #4663, and #4669. The requester waived the human change summary.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
