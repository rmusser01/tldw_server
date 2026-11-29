---
id: TASK-15703
title: Plan Web Scraping Phase 6 staged provider split
status: In Progress
labels:
- web-scraping
- planning
dependencies:
- TASK-15702
references:
- Docs/superpowers/specs/2026-11-29-web-scraping-phase-6-search-provider-split-design.md
- Docs/superpowers/plans/2026-11-29-web-scraping-phase-6-search-provider-split.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Produce an executable, reviewable implementation plan for the approved Phase 6 design. Keep the legacy WebSearch path, canonical article scraper and analyzer unchanged; do not bundle the RAG double parse fix.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Document a metadata-only baseline repair, offline parity tests and reviewable provider-first checkpoints before workflow extraction.
- [x] #2 Specify the compatibility interfaces and the exact outbound, environment-read, size, inventory and analyzer handoff checks for affected checkpoints.
- [ ] #3 Requester approves the implementation plan before application code changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no new ADR. Follow the approved modular refactor design and existing ADR-090 and ADR-105 without changing endpoint authority or crawl and Jobs ownership.
Implementation plan drafted and self-reviewed against the approved design. Five green-checkpoint stages cover the baseline inventory, boundary tests, Kagi pilot, remaining providers, workflow move, and certification. Verified referenced paths and design links. Only documentation was added, so Bandit is not applicable here. Requester plan approval and execution method are pending.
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
