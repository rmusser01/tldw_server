---
id: TASK-16440
title: Implement Web Scraping Phase 7B should_scrape_url migration
status: In Progress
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
- [ ] #3 Document passing regressions, lint, Bandit and independent reviews.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Docs/superpowers/plans/2026-12-13-web-scraping-phase-7b-should-scrape-url.md. Spec: Docs/superpowers/specs/2026-12-13-web-scraping-phase-7b-should-scrape-url-design.md. ADR required: no. Docs/ADR/105-web-scraping-crawl-and-process-local-job-ownership.md still governs crawl ownership; no public contract changes.
Refinements approved: fsrs 6.3.3 dependency check, six include boundary cases, explicit implementation and independent review roles. No analyzer changes.
Controller baseline at 6b1d954422c26effd70682408bc5055e15bbd142: fsrs 6.3.3 verified; no pertinent callers or patches; 103 passed including inventory parity; Bandit and Ruff clean on both production files.
Characterization on original: 44 passed. Red: 44 passed, only test_owner_and_legacy_exports failed (AttributeError: filters has no should_scrape_url). Green after move: 45 passed. Both fresh interpreter import orders confirmed object identity.
Verification: planned seven-file suite run once post-move, 148 passed (454 warnings, 57.14s), including inventory equality. Ruff I001/F401 on article imports, full Ruff check on all three Python files and format check on new test passed. Bandit exited 1 only for 13 low B101 pytest assertions, all inspected; zero production findings or suppressions.
Self-review: exact definition and docstring match the original, independent of is_content_page. Only four explicit re-exports and the move in production; no analyzer or caller changes. Both generated inventories add the test legacy import at line 6 and shift the unchanged build_browser_headers import in filters.py from 304 to 338, verified against source. Scope limited to six authorized paths. AC 3 and closure pending controller review.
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
