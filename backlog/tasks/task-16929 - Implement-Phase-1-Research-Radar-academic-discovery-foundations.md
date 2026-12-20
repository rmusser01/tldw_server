---
id: TASK-16929
title: Implement Phase 1 Research Radar academic discovery foundations
status: In Progress
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review TASK-16928 on current dev. Recover bounded OpenAlex evidence and provide validated resumable OpenAlex and arXiv search pages for future Watchlists.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Validate OpenAlex inverted indexes and preserve evidence and metadata through discovery.
- [ ] #2 Provide typed, bounded, owner-bound incremental pages and explicit coverage failures for both providers.
- [ ] #3 Record design review, ADR check, tests and verification.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reviewed Docs/Product/Research_Radar_PRD.md and Docs/superpowers/plans/2026-12-20-research-radar.md against origin/dev 2d889eb3534. ADR required: no for Phase 1 internal Discovery pagination via existing approved provider clients under Docs/ADR/026-security-outbound-egress-and-ssrf-policy.md. Preserve V2 gateway policy, no schema, route or scheduler changes. Defer new storage ADR to Stage 2. Default Python 3.11 failed importing itertools.batched. Using project Python 3.12 environment.
Step 1.1 red KeyError for missing abstract_status, then 39 OpenAlex and discovery adapter tests passed. Python 3.12 baseline 2614 discovery tests passed. Plan revised to cover approved routes, rights, search clocks, late arrivals and incomplete coverage.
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
