---
id: TASK-17791
title: Make the Writing Playground fill its row and fit on mobile
status: In Progress
labels:
- webui
- writing-playground
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Writing Playground route wrapper is a flex row, so the page sizes to its content. On desktop it stays 880 px wide (1087 px with a session open) at 1280, 1440 and 1920 px viewports. At 390 px it is 600 to 807 px wide inside a wrapper that hides overflow, so Generate and Settings are off screen and cannot be reached. Same fault as TASK-17790 on the Research Workspace.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The page fills its row at 1280, 1440 and 1920 px with and without a session open, measured in a real browser before and after
- [ ] #2 At 390 px the Generate and Settings buttons are on screen and the page scrolls normally
- [ ] #3 At 390 px every writing preset can be reached
- [ ] #4 The unsupported-server notice still looks right
- [ ] #5 WritingPlayground tests show no new failures compared with origin/dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
