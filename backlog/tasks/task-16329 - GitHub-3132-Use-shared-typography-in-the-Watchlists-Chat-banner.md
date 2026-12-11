---
id: TASK-16329
title: 'GitHub #3132: Use shared typography in the Watchlists Chat banner'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4638
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 type and control scale migration in the Watchlists source banner in the Chat composer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The banner uses shared 12 px captions and 32 px Return and Dismiss controls.
- [x] #2 Long source titles can use two lines and both actions fit on narrow screens.
- [x] #3 Keyboard Return navigates to the originating Watchlists view and Dismiss clears the banner while preserving the draft and selected sources.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base a9c8ed75fc598b17459ae321704500ba5acc19d5. No new ADR required. ADR-151 governs the Chat workbench. The Watchlists handoff is described in Docs/Design/2026-12-05-chat-horizon-2-knowledge-canvas-multimodal-spec.md, section 2.2.

The banner uses shared captions and 32 px controls. Long source titles can wrap to two lines and the actions reflow below the title in narrow layouts. A focused typography assertion failed before implementation. Chromium reproduced single-line truncation, a 16 px Return control, and a 20 px Dismiss control at 320 px.

After implementation, 32 focused Vitest tests and scoped ESLint passed. Chromium at 320 × 480 and 900 × 760 px verified text sizes, title wrapping, contrast, visible focus and keyboard Return and Dismiss in both themes. The integration tests covered return navigation and preservation of the draft and selected sources on dismissal. Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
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
