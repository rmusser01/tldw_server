---
id: TASK-15855
title: Honor login splash preferences and protect keyboard dismissal and canvas resizing
status: Done
labels:
- webui
- extension
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Login forces the splash through saved opt-out and empty card choices. The dismissal key reaches the covered field or action. Rotating the running animation resizes its backing canvas while its effect still paints the old viewport. Follow up on TASK-15723.551, .552 and .553 in PR #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A normal login on WebUI and extension respects the switch, selected pool and duration, including an empty selection and profiles without prior settings. Named previews still work.
- [x] #2 Enter, Space and printable keys dismiss a splash once without activating or editing the covered control. Original focus remains available and modifier-only keys leave it open.
- [x] #3 Resizing the running minimal_fade effect in both directions updates background and glyph geometry in one animation loop and preserves duration. Reduced motion stays canvas-free.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No published PR owns the splash event, hook, overlay or canvas at dev c5549047dd. Verify preferences in both shells; verify key propagation and effect geometry with the real keyboard and canvas. The current settings registry and shared overlay already own these behaviors. No new ADR required.
Seven shared and two WebUI checks failed on dev. The registered typewriter still painted 800 × 480 after rotation to 320 × 800. The fixed branch passed 65 shared splash tests in 13 suites, eight WebUI provider tests, both ESLint scopes and the full WebUI typecheck. Three real Chromium journeys on /settings/splash verified opt-out and empty card selection after reload, named and random previews, Enter and Space held through dismissal, printable keys over a focused input, all 36 glyphs after rotating both ways, one animation loop in the controlled-clock test, and static reduced motion. The WebUI browser used the normal login-success event and controlled HTTP; credential and single-user event emitters were covered by the shared tests. No Python files changed. Existing help text already describes the corrected behavior.
Published against dev in https://github.com/rmusser01/tldw_server/pull/3816. Repository hooks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A pending login now waits for saved preferences. Both clients respect disabled splashes and an empty card list, and named previews remain available. The modal consumes its dismissal key and returns focus. The running canvas uses the current parent dimensions while retaining the effect clock and dismissal timer.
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
