---
id: TASK-16874
title: Use plain Chat panel names in workspace controls and landmarks (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Existing primary labels still describe the Chat workspace as a cockpit with rails. Use the same panel terminology for keyboard, screen reader, mobile and visible controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replace cockpit and rail jargon in the English layout switch, landmarks and summaries across fallback and locale strings.
- [x] #2 Exercise panel navigation, focus mode and mobile state changes and keep internal layout values unchanged.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Updates English labels and exposes only the applicable panel summary in the existing shared workspace. bunx vitest run --maxWorkers=2 Playground.cockpit- PlaygroundStatusStrip.first-slice chat-notes-color-classes.guard.test.ts passed 202 tests after red label and duplicate-summary regressions. All 16 changed English values matched across locale forms. Playwright Chrome on the actual shell with seeded panels at 320/375/768/1024/1280/1920 verified keyboard panel changes, Escape, skip link, focus mode, preserved draft and no overflow. Real-server Playwright listed 24 tests but no configured API key was present to run them. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replace cockpit and rail terminology on Chat panel controls and prevent the desktop panel summary contradicting mobile state.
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
