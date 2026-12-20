---
id: TASK-16936
title: Research Radar Phase 5A paper exploration and Phase 4 review
status: In Progress
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Update Docs/Product/Research_Radar_PRD.md and Docs/superpowers/plans/2026-12-20-research-radar.md, review handoff, then add opt-in one-hop related papers from retained observations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Revise requirements and Stage 5 roadmap with ADR assessment and release gates
- [x] #2 Review Phase 4 and cover actionable findings
- [x] #3 Explore similar papers, citers and references through a bounded authorized provider call
- [ ] #4 Support live and frozen cards with scoped UI and deterministic tests
- [ ] #5 Record verification and deployment instructions
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no for 5A. Docs/ADR/026-security-outbound-egress-and-ssrf-policy.md, ADR-343, ADR-344 and ADR-345 govern checked requests and retained evidence. No new persistence or scheduling contract.
Stage 5A uses Firecrawl Research Index only for bounded on-demand expansion. Plan stages cover the roadmap update, Phase 4 review, provider, API, UI and verification.
5A (RR-11) covers one-hop expansion, 5B (RR-12) passage inspection and 5C (RR-13) opt-in citation watches and provider evaluation. References are the Firecrawl Research Index and related-paper API. Phase 4 review found that the exact observation GET ignores the account assertion supplied by the existing scoped client. Apply the same identity check as handoff.
Phase 4 review. A blocked refresh aborted sibling Media reuse and two memberships of the same paper competed for one import lease. Share one batch lease per work, validate each membership and preserve independent receipts. Different observations get version_conflict. The handoff API suite passed 17 local cases and the Media suite passed 15. PostgreSQL is being verified separately. The evidence GET account guard and regression ship with the scoped exploration route. Bandit on the touched production and test files found no issues (test assertions excluded).
Verified all 18 handoff cases including PostgreSQL in its isolated fixture. New provider, normalization and API suites passed 52 tests. Existing route and Media tests passed 43 tests. Confirmed no automatic call, no silent seed upgrade, no self-link via a later alias, scoped access before and after lookup, and unchanged frozen selection after partial and failed requests. The fast local CI checks passed, including Ruff, mypy ratchets, compilation, repo guards and Bandit. Regenerated the checked API fingerprint and route list. The discovery operation uses a fixed Firecrawl endpoint and remains off without opt-in plus server credentials.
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
