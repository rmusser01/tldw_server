---
id: TASK-16351
title: 'GitHub #3132: Use shared typography in the Chat agent Lesson Review card'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4948
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to the Lesson Review card. Keep generated titles, the owner-review badge, and the three-line excerpt readable in the narrow composer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Lesson Review title and captions use shared typography. Review actions have 32 px minimum targets with visible keyboard focus.
- [x] #2 Long lesson titles and excerpt text wrap at a narrow width. The preview remains capped at three lines.
- [x] #3 Verify that a pending proposal renders and can be dismissed through the composer. Verify optional action callbacks with a synthetic proposal and mock handlers.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-140 governs lesson ownership and promotion, and ADR-151 governs the adaptive Chat workbench. The presentation update follows those decisions. Base a97effb9ced29c2e3d2615c32c97702c02f2d559.
The Lesson Review card uses shared body and caption typography, a wrapping title and owner-review badge, and a three-line excerpt that wraps long words. Each review action has a 32 px minimum height and visible keyboard focus.

The new composer regression failed on the dev base, and the 320 px Chrome fixture reproduced the old excerpt overflow and compact action sizes. All 21 focused tests and scoped ESLint passed after the update. Chrome fixture checks passed at 320 px and 760 px in both themes, plus the dismiss-only, owner, and completed-proposal states. The connected composer test dismissed a pending proposal through the store. Browser fixtures used synthetic proposals and mock handlers for optional actions.

The UI type checker reports the same 32 diagnostics as the dev base. Bandit completed on the touched scope and reported zero Python lines. The shared file patches from PRs #4703, #4714, #4739, and #4943 apply cleanly. The requester waived the human change summary.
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
