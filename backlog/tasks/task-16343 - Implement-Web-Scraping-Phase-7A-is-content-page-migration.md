---
id: TASK-16343
title: Implement Web Scraping Phase 7A is_content_page migration
status: In Progress
dependencies:
- TASK-16185
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Move the existing predicate into filters, preserving the legacy callable, consumer behavior and preflight.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Characterization and ownership checks pass.
- [ ] #2 Both callers use canonical filters with preserved timing and behavior; inventory regenerated.
- [ ] #3 Scoped regression, independent reviews and security comparison recorded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-105 crawl and callback ownership unchanged.
Baseline 75863214e0. Two checkpoints: predicate ownership then consumer imports. Both require independent specification and quality reviews.
A: baseline 320 passes; 37 characterization cases green, ownership red, 56 focused and 358 scoped passes after move. Both cold import orders passed. Inventory gained one test and one shifted line. Specification and quality reviews passed. Bandit production zero; test B101 84 to 91.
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
