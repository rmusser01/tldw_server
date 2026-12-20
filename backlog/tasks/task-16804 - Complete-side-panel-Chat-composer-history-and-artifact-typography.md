---
id: TASK-16804
title: Complete side-panel Chat composer, history and artifact typography
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply #3132 N25 shared type roles to the remaining side-panel Chat controls, voice settings, history metadata and artifact display.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Remove arbitrary pixel type sizes from Sidepanel/Chat. Distinguish captions, controls and uppercase headings.
- [x] #2 Preserve keyboard actions, touch targets and readable content at narrow widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the shared Chat type scale and keep ADR-098 reporting advisory.
Vitest Sidepanel Chat composer, history and artifact checks passed 304 tests in 25 suites and a final focused rerun passed 39 tests. Chrome at 320/390/1280 px verified generated 11/12/13px roles, touch height, keyboard pin and no page overflow with a long provenance label and wide table. Strict project, strict ratchet, scoped TypeScript, diff checks and shared UI lint passed after tightening the composer ceiling by one line. Bandit had no Python to scan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Removed remaining pixel type sizes in side-panel Chat. Used shared labels, captions and control sizes, wrapped artifact actions, and preserved touch targets.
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
