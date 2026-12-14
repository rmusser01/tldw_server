---
id: TASK-16438
title: Design and plan Web Scraping Phase 7B should_scrape_url migration
status: In Progress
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
- [ ] #2 Obtain design approval before writing a test-first implementation plan.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design: Docs/superpowers/specs/2026-12-13-web-scraping-phase-7b-should-scrape-url-design.md. ADR required: no. Docs/ADR/105-web-scraping-crawl-and-process-local-job-ownership.md remains unchanged; no change to the public filtering contract or crawl ownership.
Option 1 selected: direct re-export and independent predicate; no shared list or factory. Awaiting design approval before planning. Documentation only; no Python or Bandit scope.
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
