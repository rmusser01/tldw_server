---
id: TASK-16409
title: Forward the live lease requirement through Jobs completion
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fresh PDF upload on PR #3480 stayed in processing because both SQL completion branches reference an undefined require_live_lease after dev integration. Preserve opt-in expiry checks and normal completion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Default completion and strict lease rejection work on the shared finalizer
- [x] #2 Fresh PDF job returns a terminal result
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Discovered during TASK-15505.6. ADR required: no. Restore existing completion contract. Plan Docs/superpowers/plans/IMPLEMENTATION_PLAN_qa_heading_budget.md.
Default completion and both overrides reproduced NameError before forwarding the flag. SQLite transaction suite 7 passed and 5 Jobs workflow-only cases skipped. Fresh job 1 completed in 123 s for 922 pages and a byte-identical 4,721,064-byte PDF. Ruff clean. Bandit reported existing manager B608 and test assertions only. PR #3480.
Renumbered after a collision with the flashcard search task on dev. PR #3480, Detect changes run 49096563178.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored the existing completion contract for default and strict workers by forwarding require_live_lease to the shared finalizer. No schema or lease semantics changed.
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
