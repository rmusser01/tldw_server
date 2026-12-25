---
id: TASK-15983
title: Plan Web Scraping Phase 6 staged provider split
status: Done
labels:
- web-scraping
- planning
dependencies:
- TASK-15982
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
- [x] #3 Requester approves the implementation plan before application code changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no new ADR. Follow the approved modular refactor design and existing ADR-090 and ADR-105 without changing endpoint authority or crawl and Jobs ownership.
Implementation plan drafted and self-reviewed against the approved design. Five green-checkpoint stages cover the baseline inventory, boundary tests, Kagi pilot, remaining providers, workflow move, and certification. Verified referenced paths and design links. Only documentation was added, so Bandit is not applicable here. Requester plan approval and execution method are pending.
Requester approved the review corrections and subagent-driven execution on 2026-11-30. Six cache and provider baseline tests passed during review. The plan now requires deterministic capture failure, retargeted cache and 4chan tests, and pinned execution tracking. Bandit is not applicable to this documentation-only planning task.
Renumbered from TASK-15703 during the Phase 6 rebase because dev already uses the original ID.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed and approved the staged Phase 6 plan. RAG repair, legacy WebSearch, and the pre-scrape analyzer remain out of scope.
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
