---
id: TASK-18275
title: Keep null workflow inputs null instead of rendering the text None
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
_resolve_config_templates in Workflows/engine.py renders a template whose input is null as the text "None". Watchlist audio now sends empty text instead (TASK-18263), and multi_voice_tts and the audio script step carry their own guards, but every other workflow still receives "None". Found in the Opus review of TASK-18263.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A step setting that is a single input reference with a null value reaches the step as null
- [ ] #2 A missing input behaves as before
- [ ] #3 Built-in steps are checked for code that relied on the text None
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
