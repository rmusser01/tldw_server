---
id: TASK-16334
title: 'GitHub #3132: Use shared typography in the Chat workbench Terminal panel'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4669
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to Terminal in the Chat workbench. Keep terminal ownership, controls, warnings, and scrollback readable in a narrow inspector.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Terminal panel uses the shared 14 px title, 12 px captions, and compact control heights. Scrollback stays monospace with 18 px line spacing.
- [x] #2 Authority labels, header actions, and long cleanup warnings fit a narrow inspector.
- [x] #3 Scrollback, owner command input, read-only Agent Shell presentation, and existing actions are verified with synthetic fixture data.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-140 governs terminal lifecycle and authority separation. ADR-151 governs placement in the Chat workbench. This work changes the panel presentation. Base 7afe0a73fc93d020aaea2fb8e8a35a0a94ef4442.
The Terminal panel uses the shared body and caption roles. The scrollback uses 18 px lines to match the existing PTY row calculation. Header controls and cleanup warnings wrap in the narrow inspector.

The focused Vitest regression failed before the change. The workbench slot, Zone 4, and semantic token suites passed after the change (14 tests). Scoped ESLint passed. Chrome fixture checks passed at 320 px and 900 px in light and dark themes, plus the 320 px empty state. The fixture verified typography, contrast, wrapping, keyboard actions, and ownership with a stubbed terminal host.

The UI type checker reports the same 32 diagnostics as the dev base. Bandit completed on the touched scope and reported zero Python lines. Patch checks passed for the shared test file changes in PRs #3071, #4640, and #4663. The requester waived the human change summary.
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
