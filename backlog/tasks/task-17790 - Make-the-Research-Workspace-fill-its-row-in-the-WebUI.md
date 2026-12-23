---
id: TASK-17790
title: Make the Research Workspace fill its row in the WebUI
status: Done
labels:
- webui
- research-workspace
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
At a 1440 px viewport the Research Workspace is about 1153 px wide inside a 1392 px row, leaving an empty strip on the right. The route wrapper is a flex row, so its child shrinks to its content width. Seen on 2026-12-23 during the TASK-12020.45 browser run; that work did not cause it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The workspace fills its row at 1280, 1440 and 1920 px, measured in a real browser before and after
- [x] #2 At 390 px the workspace fills the viewport and its mobile tabs still switch panes
- [x] #3 The loading and gate states of ResearchWorkspaceRouteGate still look right
- [x] #4 ResearchWorkspace tests show no new failures compared with origin/dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-17771, which the unpushed branch codex/open-workspace-copy already uses.
Cause: both route wrappers were flex rows, so any child without its own width shrank to its content. That hit the workspace, its loading skeleton and its error card. Fixed on the wrappers (flex-col) rather than on the workspace root, which would have left the skeleton and error card narrow.
Chromium, stubbed API, WebUI dev server, workspace width before -> after: 1280 px 1154 -> 1232, 1440 px 1154 -> 1392, 1920 px 1154 -> 1872 (row width each time). 390 px stays 390 and the Sources, Chat and Studio tabs switch panes. Skeleton 648 -> 1392 at 1440 px and 208 -> 390 at 390 px; error card 496 -> 1392 (now centred). Pending, unavailable and shared states look the same. No horizontal page overflow.
Tests: the extended wrapper check failed before the fix and passes after; the desktop-layout and route-gate files pass (71). Wider ResearchWorkspace run on a heavily loaded machine: 50 failures on origin/dev and 71 with the fix. Failures present only with the fix either passed on a rerun with retries or also failed on unmodified code. No failing file imports the changed routes. Shared UI lint: 0 failures.
Not checked in a browser: the wrapper in apps/tldw-frontend/extension/routes, which gets the same class and is covered by the wrapper test only. ADR required: no; a one-class layout fix.
Code review (Fable, in place of Qodo and CodeRabbit): ready to merge, no critical or important findings. Followed up by viewing two more states in Chromium. At 1440 px the requested-workspace card goes from 747x807 to 1360x128 and the restore-error card from 555x807 to 1360x124; at 390 px both keep their 358 px width and shrink to their content height. The wrapper test now also requires w-full.
TSX only, no Python scan. No documentation describes this layout. Possible follow-up from the review, not verified in a browser: option-writing-playground.tsx uses the same row wrapper around a root with no width.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Research Workspace, its loading skeleton and its error card now fill the page row. Added flex-col to the two route wrappers and extended the existing wrapper test to require it.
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
