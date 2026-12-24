---
id: TASK-17748
title: Compare details of two findings by meaning, not by wording
status: In Progress
labels:
- research-workspace
- comparison
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A run of the frozen pairs on a real local model found 1 of 5 true conflicts. Two were lost because the sources word the same detail differently, which the pair rules counted as a difference in context. One was lost because the two answers used different kinds of direction and one source did not list a detail that its finding names.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two findings that word a detail differently, or of which only one lists it, are compared by a model answer for that pair: same, different or unclear.
- [x] #2 Without a clear answer (unclear, failed, refused, unreadable) the detail stays unknown and the pair is Not settled, never a conflict.
- [x] #3 The question to the model holds only the two confirmed findings and their details, no document text, and says that its texts are untrusted.
- [x] #4 Verdicts are stored with the run, validated before it is saved, and earlier saved runs still open.
- [x] #5 The preview counts the extra calls, and earlier results are marked as made with older rules.
- [x] #6 Rules and prompts are tuned only on separate development pairs. The frozen pairs are run once afterwards and every error is recorded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Independent review on 2026-12-23: 11 findings, all fixed test-first. The serious one: a 'same' answer could settle a detail whose check had failed, which could give a false conflict. Final code: extraction, pair rules, store (38), API (45) and jobs (61) suites pass, 35 screen tests pass. Ruff, mypy, Bandit, ESLint and strict TypeScript are clean. Frozen pairs: 8 of 10 conflicts, no false one.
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
