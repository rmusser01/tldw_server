---
id: TASK-17052
title: Explain every refused Research Radar copy
status: To Do
labels:
- research-radar
- follow-up
dependencies:
- TASK-17053
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A saved copy of another arXiv version, or one whose identifiers no longer match, still shows the access message. Older observations that hold only an arXiv DOI do not match Media with an arXiv ID.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each case has its own message without revealing copies the reader may not open
- [ ] #2 An observation with only an arXiv DOI matches Media with the same arXiv ID
- [ ] #3 Tests cover SQLite and PostgreSQL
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
