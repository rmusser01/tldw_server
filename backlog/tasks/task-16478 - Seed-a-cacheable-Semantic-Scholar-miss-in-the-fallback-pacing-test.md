---
id: TASK-16478
title: Seed a cacheable Semantic Scholar miss in the fallback pacing test
status: In Progress
labels:
- testing
- media
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The mixed fallback fixture supplies an error for a known DOI miss. Errors deliberately bypass caching, adding a provider lookup and wait. Match the provider 404 result already covered by the cache contract.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep the exact provider calls, two pacing waits and final identifiers.
- [x] #2 Verify error and miss behavior and run the cache and media suites with and without the cache serialization change.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on dev d9d14e14739 and #4704. One of 20 enrichment tests fails on dev and the expanded PR run fails the same assertion. No ADR required. Only the test input changes, preserving the existing cache contract.
All 212 cache, navigation and reference tests passed on dev with the corrected fixture. All 214 passed in the local merge with #4704 c8ad96859d0, including the two new serialization checks. The existing nine provider cases independently distinguish 404 misses from 429 and 503 responses. All fast CI phases passed including 117 static lint cases and the changed test file. Both Ruff checks passed. No production mypy scope. Bandit only reported existing test assertions. No documentation or runtime changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the provider’s cacheable 404 result for the known DOI. The fallback test still requires the three exact lookups, two waits and both paper identifiers. Keep transient errors uncached.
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
