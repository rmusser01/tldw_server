---
id: TASK-18310
title: Stop the speech step from rendering finished text as a template
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workflow engine fills in the templates of a step, and then the tts step (Workflows/adapters/audio/tts.py) renders its input again. Text that came from an article or a model can therefore contain template code that runs in the sandbox: it can read the run context, call engine hooks such as add_artifact, or loop long enough to block the event loop. Watchlist audio briefings are closed off, because their script step removes braces (TASK-18274). Other workflows that send outside text to the tts step are not. run_map_adapter passes unresolved settings and depends on this render, so it cannot simply be removed. A briefing script stored before TASK-18274 can also still contain braces when a retry reuses it. Found in the Opus review of TASK-18274.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Template code inside a value that the engine already resolved is spoken as text and not run
- [ ] #2 Map steps with templates in their speech settings still work
- [ ] #3 Other steps that render resolved text a second time are listed and fixed or filed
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
