---
id: TASK-16425
title: Implement Web Scraping Phase 7A is_content_page migration
status: Done
dependencies:
- TASK-16424
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Move the existing predicate into filters, preserving the legacy callable, consumer behavior and preflight.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Characterization and ownership checks pass.
- [x] #2 Both callers use canonical filters with preserved timing and behavior; inventory regenerated.
- [x] #3 Scoped regression, independent reviews and security comparison recorded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-105 crawl and callback ownership unchanged.
Baseline 75863214e0. Two checkpoints: predicate ownership then consumer imports. Both require independent specification and quality reviews.
A: baseline 320 passes; 37 characterization cases green, ownership red, 56 focused and 358 scoped passes after move. Both cold import orders passed. Inventory gained one test and one shifted line. Specification and quality reviews passed. Bandit production zero; test B101 84 to 91.
B: 40 legacy checks passed, then three expected guard failures before switching imports, then 53 focused passes. Review found inherited tenant policy could affect Watchlists test. Reproduced with denied example.org; isolated the test and verified green with same denial. Final scoped suite 362 passed, including both endpoint handoffs. Final independent review passed. Inventory: two production imports removed, two test imports added across both checkpoints. Protected diff empty. Bandit: zero production findings, only expected test B101 (84 baseline, 99 final), no suppressions. Full repo and hosted CI not run.
Renumbered from TASK-16343 during Phase 7A publication because dev assigned that ID to a different task.
Publication rebase: regenerated tracked locations including Watchlists and the Collections line shift. No Collections code changes. Planning task is now TASK-16424.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Canonical filter owns the unchanged predicate. Legacy callers keep the same binding and both migrated consumers retain their original import timing and callbacks. Preflight unchanged.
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
