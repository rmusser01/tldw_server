---
id: TASK-16546
title: Keep newer Workflow Editor changes when a local import finishes late
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review follow-up for #5866 and TASK-16535.1. File.text() may finish after another edit, a new canvas or a change of owner. Ignore stale imports without discarding newer work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A delayed import cannot replace edits, a different editor view or a different owner.
- [x] #2 A valid unchanged import still replaces the canvas and marks it unsaved.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on 8cb3bffe36d in WorkflowEditor.unsaved.test.tsx. The file replaced New draft with Imported. Follow Docs/superpowers/plans/2026-12-17-workflow-editor-ux-quick-wins.md. ADR assessment: no new decision. Apply the existing editor snapshot comparison and owner lifecycle.
PR https://github.com/rmusser01/tldw_server/pull/5866. Verified 942 tests across 87 files, 63 extension entry checks, WebUI TypeScript and focused ESLint. Six delayed file tests cover a newer edit, a local rename, owner change, view change, unmount and a successful import. Parent PR #5861 must land before this PR is queued.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check the canvas, owner and view captured before opening the picker. Cancel superseded imports and pending reads when typing a name or leaving the editor. Import unchanged files as unsaved work.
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
