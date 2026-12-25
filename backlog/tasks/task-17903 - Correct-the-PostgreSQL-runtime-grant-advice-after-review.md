---
id: TASK-17903
title: Correct the PostgreSQL runtime grant advice after review
status: In Progress
labels:
- postgres
- docs
- db
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The review of TASK-17902 (PR #6001) left five minor points: the refusal says the guide lists the grants for writing, which is only partly true; the guide does not say who can run the schema access grant; the TASK-17902 record claims the document generator message separates hidden from absent tables; a role without access to schema public still gets a generic error; and a data table job can show its owner the raw ChaChaNotes error.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A role without access to schema public is refused with the grant to run, with or without table grants
- [ ] #2 The refusal no longer says the guide lists every grant for writing
- [ ] #3 The guide says the schema access grant needs the schema or database owner, and the published copy matches
- [ ] #4 The TASK-17902 record states the document generator limit
- [ ] #5 A data table job that cannot open ChaChaNotes or read its chat messages stores a fixed error code, logs the detail and stays retryable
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
