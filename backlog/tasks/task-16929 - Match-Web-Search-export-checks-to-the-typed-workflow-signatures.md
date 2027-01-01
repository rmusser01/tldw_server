---
id: TASK-16929
title: Match Web Search export checks to the typed workflow signatures
status: Done
labels:
- tests
- websearch
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The compatibility test expects stale annotations after 1702f9c8f6b. Verify the optional endpoint and typed callback while preserving the checks for public re-exports and asynchronous entry points.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The workflow export test checks the two current annotations and retains identity, module, coroutine and full signature assertions.
- [x] #2 Verify the unchanged adjacent contracts and the combined draft with the repaired test.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced the signature failure on dev at 2d889eb3534 and the #5686 integration. Keep the separate logging repair in #5863. ADR required: no. This updates a test of the existing contract without changing the registry or provider dispatch discussed in Docs/ADR/311-canonical-backend-search-engine-registry.md.
The compatibility test failed on unchanged dev. After the two-line test correction, 202 Web Search checks passed. With #5686 and #5863, 258 passed. Both runs skipped the same 11 manual provider placeholders. Bandit reported identical findings with suppressions ignored. The Python guard, Ruff and shard checks passed. Mypy excluded this test file.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check the optional API endpoint and the typed selector callback declared by the Web Search workflow. Keep export identity, module, coroutine and all remaining signature checks. No runtime or public API changes.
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
