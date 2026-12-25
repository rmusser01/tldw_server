---
id: TASK-17846
title: Judge whether a scheduled question's sources are relevant before reporting
  a finding
status: To Do
labels:
- scheduled-tasks
- rag
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Recurring Question reports a finding for any source the search returns, because min_score defaults to 0 and scores are not comparable between sources. Seen in the review of TASK-17831: "What is the latest heron count?" reported a shopping note with medium confidence, since notes match on any one word such as "what"; an exact document match scored 0.005 and was labelled low; min_score 0.6 hid that exact match; the high_confidence_only preset changed nothing. With the default scope, a daily question can produce a false finding every day. The search changes in PR 3480 affect the same ranking, so start from the version of dev that has them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A source that shares only common words with the question is not reported as a finding, for documents, notes and chats
- [ ] #2 An exact match in any of the three sources is a finding
- [ ] #3 The confidence label ranks a close match above a loose one, whichever source it comes from
- [ ] #4 The high_confidence_only preset reports fewer findings than the default on the same library
- [ ] #5 The user guide no longer warns that any matching text counts as evidence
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
