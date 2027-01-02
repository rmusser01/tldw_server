---
id: TASK-16806
title: Complete full-page Chat composer typography and research fallback controls
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish #3132 N25 in full-page composer voice settings, send hints, mentions, tool status, model availability and research history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared label, caption and control sizes throughout the composer.
- [x] #2 Long research context and actions wrap in narrow panels without losing keyboard access.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply existing Chat typography and focus conventions without changing the ADR-098 reporting policy.
Five red regressions reproduced small type and duplicate confirmations. Vitest 146 passed in 20 suites, focused rerun 18 passed. Chrome using extracted fallback markup and real tool and mention rows at 320/390/1280 px verified long strings, Enter, Escape, focus return and touch heights. Strict TypeScript, ratchet, scoped TypeScript, shared UI lint and diff checks passed. Bandit had no Python files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared sizes and voice field names, wrapped research text and consolidated follow-up confirmation so the same research run cannot open prompts in two sections. Tightened the composer line ceilings.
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
