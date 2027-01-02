---
id: TASK-16490
title: TTS - Keep periodic history retention off the shared API event loop
status: Done
labels:
- tts
- performance
references:
- Docs/superpowers/evidence/TASK-16486/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During TASK-16486 the cleanup probe and schema validation blocked the server loop for 6.655 seconds. Run each pass in a worker and keep cleanup ownership intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise database creation, purge and close in one worker outside the API loop.
- [x] #2 Preserve PostgreSQL and SQLite cleanup, stop and failure behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. No new decision. Preserve ADR-020 storage and current cleanup behavior. See TASK-16486.
The regression originally found the API thread performing all three operations. The same worker now opens, purges and closes. 263 startup, retention and media tests passed. All 13 cleanup tests passed again after formatting. Ruff passed. Bandit found only five pre-existing B108 test literals compared to HEAD, excluding test assertions. No known skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved each history retention pass onto a worker while keeping scheduling, cancellation and backend-specific cleanup intact.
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
