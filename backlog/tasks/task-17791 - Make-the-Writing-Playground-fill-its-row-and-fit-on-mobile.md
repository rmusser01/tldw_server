---
id: TASK-17791
title: Make the Writing Playground fill its row and fit on mobile
status: Done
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
- [x] #1 The page fills its row at 1280, 1440 and 1920 px with and without a session open, measured in a real browser before and after
- [x] #2 At 390 px the Generate and Settings buttons are on screen and the page scrolls normally
- [x] #3 At 390 px every writing preset can be reached
- [x] #4 The unsupported-server notice still looks right
- [x] #5 WritingPlayground tests show no new failures compared with origin/dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: the route wrapper was a flex row, so the page, which has no width of its own, sized to its content. Same fault as TASK-17790. Fix: stack the wrapper as a column.

Wider scope from the two Fable reviews (used in place of Qodo and CodeRabbit), all findings fixed:
- Preset row scrolls inside a padded wrapper, so focus and high-contrast outlines are not clipped. The selected preset is kept in view when it changes or the row narrows.
- The top bar wraps on phones, so the session name and model field stay readable.
- On narrow screens the session drawer starts closed when a session is active, and closes after a session or scene is picked. With no session it still opens, since picking one is the next step.
- Enter and Space on a session row's menu button no longer open the session.
- The annotation column follows the width of the editor row, not the window, and its cards are re-measured when that row changes size.

Measured in Chromium with a stubbed API, before and after:
- Page width at 1280/1440/1920 px: 880 (no session) and 1087 (session) at every size before; 1232/1392/1872 after, the full row. Unsupported notice: 498 before, full row after. Page heights unchanged.
- At 390 px: page 600 to 807 px wide and clipped before; 390 after. Generate and Settings were off screen before; both on screen and clickable after. Every preset reachable by wheel and by arrow keys.
- Annotation column at 1280 px with both sidebars and split view: hidden, leaving the editor 218 px. At 1920 px it shows.

Tests: baseline on origin/dev 541 tests, 0 failed. Final code 550 tests, 1 timeout on an overloaded machine (WritingPlayground.inspector-tabs, "enables annotation AI actions when the selected model resolves a provider"); it passes 3 of 3 alone and takes 41 s on unmodified dev. Shared UI lint gate: 0 failures. Three baseline tests ran at a narrow width and relied on the drawer staying open; they now open it first, assertions unchanged.

Not checked: Firefox and Safari; a real server; full tsc; the annotation column with real annotations in a browser (its classes were measured in the real editor row). The extension route uses a plain page shell, not a flex row, and was read, not run.

ADR required: no. Layout fix with no change to storage, APIs or shared contracts. Bandit: TSX only, no Python scan.
Added after this task was first closed, from the last review rounds (six in all, three with each of two Fable reviewers; the final verdict was ready to merge with nothing open but this note):
- Picking another session during a pending request is refused with a message, and the drawer stays open. Picking the active one closes it.
- Narrowing the window closes the session list when a session is active, and widening it restores the list as it was. The hook now owns the layout mode, and the shell takes it as a prop.
- In the drawer, picking the active scene goes to it and no longer deselects it. Trade-off: on narrow screens the way back to the session draft is a chapter or "All Projects". The pinned sidebar still deselects on click.
- Manuscript project rows and "All Projects" are real buttons, and both panel toggles report aria-expanded.

Results on the final code (b3704e6e06d): 557 WritingPlayground tests in 79 files, 0 failed, so the earlier timeout did not repeat. Shared UI lint gate: 0 failures. The Chromium measurements were repeated and match the earlier ones; at 1280, 820 and 1280 px the list was pinned, closed without a drawer, and pinned again.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Writing Playground now fills its row on desktop and fits a 390 px phone, with Generate, Settings and every preset reachable. All findings from six Fable review rounds are fixed, including the phone session drawer, window resizing, preset scrolling, top-bar wrapping, keyboard access to manuscript projects and the annotation column. Measured in Chromium before and after; all 557 WritingPlayground tests pass.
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
