---
id: TASK-16438
title: Design and plan Web Scraping Phase 7B should_scrape_url migration
status: Done
dependencies:
- TASK-16425
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Move the deprecated predicate unchanged to filters.py, preserving the old import and keeping is_content_page and preflight independent and unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Document the selected independent move and its compatibility constraints.
- [x] #2 Obtain design approval before writing a test-first implementation plan.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design: Docs/superpowers/specs/2026-12-13-web-scraping-phase-7b-should-scrape-url-design.md. ADR required: no. Docs/ADR/105-web-scraping-crawl-and-process-local-job-ownership.md remains unchanged; no change to the public filtering contract or crawl ownership.
Option 1 selected: direct re-export and independent predicate; no shared list or factory. Awaiting design approval before planning. Documentation only; no Python or Bandit scope.
Approved independent move with all four refinements. Plan: Docs/superpowers/plans/2026-12-13-web-scraping-phase-7b-should-scrape-url.md. Verified 103 existing tests passed (322 warnings) covering Phase 7A, filter, article compatibility, consumer, preflight and inventory checks. In memory, 37 Boolean cases and the AttributeError case matched the original; the ownership check failed as intended on the missing canonical function. Ruff and Bandit clean on both unchanged production files. Ruff simulation confirmed separate same-name imports avoid F401 and I001. No implementation or post-move tests in this design task.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Updated the design and wrote the test-first plan for one behavior-preserving move, with explicit re-exports, URL edge cases, ownership and signature checks, and scoped inventory verification. No runtime or analyzer changes.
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
