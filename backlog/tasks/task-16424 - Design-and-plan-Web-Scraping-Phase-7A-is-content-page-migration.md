---
id: TASK-16424
title: Design and plan Web Scraping Phase 7A is_content_page migration
status: Done
labels:
- web-scraping
- refactor
dependencies:
- TASK-16171
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Document the behavior-preserving filter move and test-first sequence only. No runtime or analyzer changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Design incorporates compatibility findings and explicit exclusions.
- [x] #2 Plan specifies baseline, red and green tests, consumer checks and inventory regeneration.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/105-web-scraping-crawl-and-process-local-job-ownership.md remains unchanged. Spec: Docs/superpowers/specs/2026-12-11-web-scraping-phase-7a-content-page-design.md. Plan: Docs/superpowers/plans/2026-12-11-web-scraping-phase-7a-content-page.md.
Reviewed against c347e1c797. Verified links, paths, snippet syntax, verbatim helper and 16 URL cases plus one exception against the original function. New ownership assertion fails as intended. Full regression suite deferred to implementation. Bandit not applicable: documentation only.
Renumbered from TASK-16185 during Phase 7A publication because dev assigned that ID to a different task.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Documented the compatibility-preserving Phase 7A design and red/green plan. No production, analyzer, test or inventory edits.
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
