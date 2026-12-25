---
id: TASK-16152
title: 'Claims: an embeddings refusal stops the reconcile sweep per owner instead
  of logging every pending claim each minute'
status: To Do
created_date: 2026-12-10 15:38
labels:
- claims
- embeddings
- backend
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-13950.221 PR L2 (review M10): while an admin denial of the embeddings provider or model lasts, the 60-second claims sweep logs one WARNING (with error_code) per pending claim per minute, and every claim stays pending. That is deliberate for now: a credential-store outage must keep retrying (ADR-086). Rate-limiting the refusal per owner needs deliver() to report the refusal to the sweep, so the sweep can skip that owner's remaining claims until the next pass.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 While a denial lasts, the sweep logs at most one refusal per owner per pass and skips that owner's other pending claims
- [ ] #2 A credential-store outage still retries every claim (ADR-086)
- [ ] #3 Tests cover both cases through the real sweep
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
