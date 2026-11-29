---
id: TASK-15702
title: Design Web Scraping Phase 6 search provider split
status: In Progress
labels:
- web-scraping
- design
references:
- Docs/superpowers/specs/2026-11-29-web-scraping-phase-6-search-provider-split-design.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Specify the approved staged split of live WebSearch providers and workflow without changing any existing behavior or the legacy implementation. This task creates and reviews the design only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Define provider-first moves followed by workflow extraction, with compatibility for current callers and public contracts.
- [x] #2 Specify offline parity checks for providers, egress, and the unchanged pre-scrape analyzer handoff.
- [ ] #3 Builder check and requester approval complete before implementation planning.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no new ADR. This implements the existing Web Scraping modular refactor design; ADR-090 and ADR-105 remain unchanged.
Builder check found ambiguity between the existing cooperative disconnect stop and actual task cancellation; the design now specifies both separately and preserves them. Existing baseline: 65 passed, 11 manual provider tests skipped after the managed-worktree fixture write permission was supplied. Requester design approval and planning remain pending.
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
