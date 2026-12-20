---
id: TASK-16440
title: Implement Web Scraping Phase 7B should_scrape_url migration
status: Done
dependencies:
- TASK-16438
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve the independent predicate, legacy exports and pre-scrape analyzer. Include the three approved implementation plan refinements.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Prove dependency readiness, the old URL contract and the red ownership check.
- [x] #2 Move unchanged predicate, explicitly re-export the four objects, refresh inventories and verify scope.
- [x] #3 Document passing regressions, lint, Bandit and independent reviews.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Docs/superpowers/plans/2026-12-13-web-scraping-phase-7b-should-scrape-url.md. Spec: Docs/superpowers/specs/2026-12-13-web-scraping-phase-7b-should-scrape-url-design.md. ADR required: no. Docs/ADR/105-web-scraping-crawl-and-process-local-job-ownership.md still governs crawl ownership; no public contract changes.
Refinements approved: fsrs 6.3.3 dependency check, six include boundary cases, explicit implementation and independent review roles. No analyzer changes.
Controller baseline at 6b1d954422c26effd70682408bc5055e15bbd142: fsrs 6.3.3 verified; no pertinent callers or patches; 103 passed including inventory parity; Bandit and Ruff clean on both production files.
Characterization on original: 44 passed. Red: 44 passed, only test_owner_and_legacy_exports failed (AttributeError: filters has no should_scrape_url). Green after move: 45 passed. Both fresh interpreter import orders confirmed object identity.
Verification: planned seven-file suite run once post-move, 148 passed (454 warnings, 57.14s), including inventory equality. Ruff I001/F401 on article imports, full Ruff check on all three Python files and format check on new test passed. Bandit exited 1 only for 13 low B101 pytest assertions, all inspected; zero production findings or suppressions.
Self-review: exact definition and docstring match the original, independent of is_content_page. Only four explicit re-exports and the move in production; no analyzer or caller changes. Both generated inventories add the test legacy import at line 6 and shift the unchanged build_browser_headers import in filters.py from 304 to 338, verified against source. Scope limited to six authorized paths. AC 3 and closure pending controller review.
Independent spec and quality review passed. Verified all 132 additional warnings came from the existing tests/conftest.py:210 asyncio event-loop policy call. No predicate warning. Full branch review found no issues. Controller reran the combined focused, compatibility, inventory, preflight, crawl and WebSearch handoff selection: 473 passed, 1 optional curl-cffi skip. Source identical and 5,406 inputs matched before/after for both predicates. Ruff clean, Bandit only expected B101 in test assertions. Protected paths unchanged. Full repository and hosted CI not run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved should_scrape_url unchanged to filters with four direct legacy re-exports and regression coverage for all six additional boundary cases. No changes to is_content_page, pre-scrape analysis or consumer behavior.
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
