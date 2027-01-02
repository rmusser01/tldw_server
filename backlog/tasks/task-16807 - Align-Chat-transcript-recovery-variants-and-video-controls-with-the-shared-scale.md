---
id: TASK-16807
title: Align Chat transcript recovery, variants and video controls with the shared
  scale
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish #3132 N25 in Common/Playground messages, including recovery actions, image variant selection, user branch counters and video metadata.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replace arbitrary pixel text sizes with shared labels, captions and controls across transcript components.
- [x] #2 Preserve keyboard behavior and wrap video and variant actions at narrow widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse existing transcript and accessibility conventions under #3132.
Vitest 256 passed across 12 suites, then 173 passed in the final focused run. Chrome at 320, 390 and 1280 px checked long prompts and asset IDs, 12/13px text, coarse-pointer heights and Enter on recovery and video controls. Strict TypeScript, scoped TypeScript, ratchet, shared UI lint and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Used the shared type scale for message metadata, recovery, image comparisons and video cards. Wrapped video controls and exposed active and expanded image variant states.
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
