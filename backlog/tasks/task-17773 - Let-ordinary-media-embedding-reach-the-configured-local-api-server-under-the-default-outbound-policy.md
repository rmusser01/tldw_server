---
id: TASK-17773
title: Let ordinary media embedding reach the configured local_api server under the
  default outbound policy
status: To Do
labels:
- embeddings
- security
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ordinary media embedding with the local_api provider is refused by the default outbound policy when the operator's embedding server is on a private or loopback address. Existing problem, found during TASK-12020.45. Workspace indexing already allows exactly the server-configured URL under ADR-030.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With default settings, embedding a media item through the configured private or loopback local_api URL succeeds
- [ ] #2 Any other private address, and a redirect away from the configured endpoint, is still refused
- [ ] #3 No broad private-address override is needed or introduced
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
