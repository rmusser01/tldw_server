---
id: TASK-17900
title: Repair stale Chat golden, ChaCha runtime and late-usage tests that fail on
  dev
status: In Progress
labels:
- testing
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three groups of tests fail on dev although the app is right. The Chat executors golden cases N06_structured_deferred and S09_structured predate TASK-15721.3174, which sends a JSON Schema natively to gpt-4o-mini. The chat-executors gate skips PRs into dev but runs for PRs into main, so the stale golden would block a release. The ChaCha PostgreSQL test of an ordinary runtime role lacks two table grants the startup check now needs. The first late-usage case creates and migrates an AuthNZ database inside a one-second wait.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The two golden cases record native JSON Schema mode and no other golden case changes
- [x] #2 The late-usage test keeps every assertion and does not depend on machine speed
- [x] #3 Every listed dev failure is repaired here or tied to an open PR with before and after results
- [x] #4 The ordinary PostgreSQL runtime role passes the current-schema check read-only and is still rejected when it can write the version
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Tests and one test fixture only.
Golden: gpt-4o-mini is on the schema-capable list added by TASK-15721.3174. Emptying that list brings the old values back. The streaming structured-result test now also covers the JSON object fallback with gpt-3.5-turbo, which S09 used to cover.
Runtime role: the check selects from message_metadata since schema 104. It also needs some privilege on ingestion_sink_receipts, because table_exists hides tables the role has no privilege on. With only those two SELECT grants added the check passes. The private migration journal stays unreadable.
Late usage: tests/conftest.py turns usage quotas on, so the first case ran 113 AuthNZ migrations, over 4 seconds, before the provider started. The shared Character completion helper now turns quotas off, which also covers three sibling tests with the same short waits. The remaining waits only guard against hangs.
The other listed failures are repaired by open PRs 5826, 5924, 5946 and 5956.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Three test repairs, no app change. Before, on dev d2a16c4539c: golden N06 and S09, the ordinary runtime role test and late usage content-timeout failed. After: 199 tests pass in the golden, streaming structured events and session error mapping files, and all 34 pass in the Notes PostgreSQL tenancy file with the open repair PRs merged in. Ruff and the commit hooks pass. Bandit reports only test assertions. Not run: the full test suite. Reviewed by an Opus reviewer, all findings fixed.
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
