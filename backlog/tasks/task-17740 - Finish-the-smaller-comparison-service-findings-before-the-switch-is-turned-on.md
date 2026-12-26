---
id: TASK-17740
title: Finish the smaller comparison service findings before the switch is turned
  on
status: To Do
labels:
- research-workspace
- studio
dependencies:
- TASK-17738
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Left over from the independent review of TASK-17738. None of these can install a wrong result or show private data to someone else. (1) comparison_jobs.reconcile tries the installation twice at once and then marks the run superseded, even if the refusal was only temporary, so the owner pays again. (2) ComparisonStore.summaries runs one query per comparison and loads every request inside a transaction, which takes the write lock on SQLite. (3) Every test runs Jobs on SQLite, so admission, cancellation and recovery with Jobs on PostgreSQL are unproven. (4) Two requests from one account in the same instant can both pass the limit of one active comparison.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A temporary refusal during installation is retried by the recovery scan and does not discard a paid result.
- [ ] #2 Listing 50 comparisons uses a fixed number of queries and does not wait for a writer on SQLite.
- [ ] #3 Request, cancel, crash and recovery are tested with Jobs on PostgreSQL.
- [ ] #4 Two simultaneous requests from one account start one run.
- [ ] #5 Saved comparisons with the same question can be told apart in the list, for example by date.
- [ ] #6 The screen names the real reason when a start is blocked. Today it says that no model is available even if the source library is down.
- [ ] #7 When the window gets the focus back, a list that was extended with Show more keeps its length.
- [ ] #8 After a workspace switch the comparison screen stays closed until the owner opens it.
- [ ] #9 Choosing the suggested label again counts as the owner's decision and is not shown as not reviewed.
- [ ] #10 Opening and canceling Compare again keeps an unsaved note and an edited research question.
- [ ] #11 If the request for the server's capabilities fails once, for example on a slow server, Compare evidence appears again without a page reload.
- [ ] #12 The environment variable CLAIMS_LLM_MODEL is used. Today it is ignored, because its name is missing from the list in config.py.
- [ ] #13 The configured timeout of a custom OpenAI-compatible provider is used. Today a call always ends after 120 seconds, which cuts off slow local models.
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
