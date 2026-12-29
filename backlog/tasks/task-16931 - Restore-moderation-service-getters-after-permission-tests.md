---
id: TASK-16931
title: Restore moderation service getters after permission tests
status: Done
labels:
- tests
- moderation
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The permission test helper assigns two module getters and leaks its last service into later classification requests. Limit both replacements to each test.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run the permissions file before classification and verify ingress denial happens before credential and provider work.
- [x] #2 Recheck the combined moderation integration for #4740, keeping the correction test-only.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment — no new decision. This test-only change leaves the existing service and database contracts unchanged. Reproduce on dev, fix the test, then verify the integration separately.
Reserve TASK-16930 for the separate MCP test repair already in progress.
Reproduced the classification failure after the permission suite on dev. The repaired order passed all 23 checks including task format. The same order led the 786 passing checks with #4740. Bandit reported the same issue types and counts with suppressions ignored. The Python guard, Ruff and shard checks passed. Mypy excluded this test file.
ADR required: no — test-only isolation fix restoring moderation service getters without changing production code or contracts. Review follow-up: patched moderation_service_mod._moderation_service and review_service_mod.ModerationReviewService on their home modules with autouse cache_clear() instead of monkeypatching endpoints.moderation (passing test_endpoint_monkeypatch_ratchet.py with 0 growth and dropping endpoints/moderation.py other count 4->2); added in-file getter/cache canonicality regression test; replaced remaining Optional[...] with | None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use pytest monkeypatch for both moderation service getters so the last permission test cannot redirect later classification requests to a stub. Keep the permission, request and provider assertions intact.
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
