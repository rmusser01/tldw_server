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
- [ ] #1 Prove dependency readiness, the old URL contract and the red ownership check.
- [ ] #2 Move unchanged predicate, explicitly re-export the four objects, refresh inventories and verify scope.
- [ ] #3 Document passing regressions, lint, Bandit and independent reviews.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Docs/superpowers/plans/2026-12-13-web-scraping-phase-7b-should-scrape-url.md. Spec: Docs/superpowers/specs/2026-12-13-web-scraping-phase-7b-should-scrape-url-design.md. ADR required: no. Docs/ADR/105-web-scraping-crawl-and-process-local-job-ownership.md still governs crawl ownership; no public contract changes.
Refinements approved: fsrs 6.3.3 dependency check, six include boundary cases, explicit implementation and independent review roles. No analyzer changes.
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
