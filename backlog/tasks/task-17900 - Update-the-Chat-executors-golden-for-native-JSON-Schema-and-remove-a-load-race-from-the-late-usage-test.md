---
id: TASK-17900
title: Update the Chat executors golden for native JSON Schema and remove a load race
  from the late-usage test
status: In Progress
labels:
- testing
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat executors golden cases N06_structured_deferred and S09_structured, and the timeout cases of test_character_late_usage_requires_valid_nonempty_content, fail on dev. The golden file predates TASK-15721.3174, which sends a JSON Schema natively to gpt-4o-mini. The chat-executors gate is skipped for PRs into dev but runs for PRs into main, so the stale golden would block a release. The late-usage test uses one-second waits that a loaded machine misses.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The two golden cases record native JSON Schema mode and no other golden case changes
- [x] #2 The late-usage test keeps every assertion and does not depend on machine speed
- [ ] #3 Every listed dev failure is repaired here or tied to an open PR with before and after results
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Tests and one test fixture only.
Causes. N06 and S09: TASK-15721.3174 lists gpt-4o-mini as schema capable, so the executors send the schema natively. Emptying that model list brings the old values back. Fallback to JSON object mode stays covered in test_chat_service_call_params, test_chat_endpoint_simplified and test_structured_generation.
Runtime version test: the current-schema check also reads message_metadata since schema 104 and ingestion_sink_receipts, and the test role had neither grant. With only those two reads added the check passes, and a writable version is still rejected. The private migration journal stays unreadable.
Late usage test: tests/conftest.py turns usage quotas on, so the first case created and migrated an AuthNZ database (113 steps, over 4 seconds) inside a one-second wait. The test now turns quotas off and its waits only guard against hangs.
Other listed failures belong to open PRs 5826, 5924, 5946 and 5956.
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
