---
id: TASK-16186
title: Fade approved scene assets in VN Play
status: Done
labels:
- vn-play
- webui
- animation
dependencies:
- TASK-283
references:
- Docs/superpowers/specs/2026-05-01-vn-play-runtime-design.md#frontend-design
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the V1 fade transitions specified for the VN Play stage. A short fade makes a newly loaded background or character sprite readable as a scene change. The runtime continues to render the approved assets supplied by the existing scene response.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A newly loaded background or character sprite fades in. Its image loads before the fade starts, and dialogue-only scene updates keep the existing images mounted.
- [x] #2 Reduced motion displays the same images immediately. An approved depth companion follows its background and legacy or missing visuals retain the existing fallback.
- [x] #3 Verify scene identity and fallback behavior in unit tests and normal and reduced motion in Chromium at desktop and phone widths.
- [x] #4 At a 390 px phone viewport, the stage background fits within the visible page width after a story choice.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design comes from Docs/superpowers/specs/2026-05-01-vn-play-runtime-design.md under Frontend Design. Use a short opacity transition on incoming artwork while dialogue and choices stay usable. Group the current depth overlay with its background. Reuse backend asset identity and honor the browser motion preference. ADR required: no. This is presentation behavior within the existing VN Play component and scene response contract.
Approved backgrounds and their depth companions share a keyed layer. A newly loaded backdrop or sprite reveals over 180 ms using CSS. Existing images retain their DOM identity through dialogue-only updates, and the browser's reduced-motion preference shows the same visuals immediately.
Verified the regression fails on the original scene stage. All 78 VN Play unit tests and both VN Play Chromium smoke tests passed. A browser fixture on the real route showed four artwork fades across the initial and next scenes at desktop width. The phone run with reduced motion showed zero fades, and both runs preserved the artwork on a dialogue-only turn.
The scoped component type-check passed. The full WebUI type-check reports TS1360 for the calendar ApiPath at apps/packages/ui/src/services/calendar.ts:367. Targeted ESLint reports only the three existing raw image element warnings, and the Impeccable detector reported zero findings. Bandit applies to Python and this feature changes only TypeScript, CSS and its task record.
Renumbered before publication after other open pull requests claimed TASK-16166.
Renumbered before publication after another open PR claimed TASK-16185.
Rechecked all 78 VN Play unit tests after syncing with dev. The complete WebUI type-check passes when it resolves the generated API paths from this worktree. The earlier calendar error came from the linked checkout's older API package.
Chromium measured a 512 px stage on a 390 px viewport with both the original markup and the fade implementation. Constrain the stage to the width available within its grid.
The new phone-width Chromium regression failed before the width correction and passed after it. The full VN Play suite passed 78 unit tests and two Chromium smoke tests. Artwork fits the 390 px phone viewport, Chromium still applies desktop fades, and the reduced-motion phone route shows zero fades.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Approved VN Play backgrounds and sprites fade in after loading. The stage fits narrow screens, and reduced motion displays the current scene immediately.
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
