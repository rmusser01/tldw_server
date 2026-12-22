---
id: TASK-17016
title: Implement Phase 1 Research Radar academic discovery foundations
status: Done
labels:
- research
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review TASK-17015 on current dev. Recover bounded OpenAlex evidence and provide validated resumable OpenAlex and arXiv search pages for future Watchlists.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Validate OpenAlex inverted indexes and preserve evidence and metadata through discovery.
- [x] #2 Provide typed, bounded, owner-bound incremental pages and explicit coverage failures for both providers.
- [x] #3 Record design review, ADR check, tests and verification.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reviewed Docs/Product/Research_Radar_PRD.md and Docs/superpowers/plans/2026-12-20-research-radar.md against origin/dev 2d889eb3534. ADR required: no for Phase 1 internal Discovery pagination via existing approved provider clients under Docs/ADR/026-security-outbound-egress-and-ssrf-policy.md. Preserve V2 gateway policy, no schema, route or scheduler changes. Defer new storage ADR to Stage 2. Default Python 3.11 failed importing itertools.batched. Using project Python 3.12 environment.
Step 1.1 red KeyError for missing abstract_status, then 39 OpenAlex and discovery adapter tests passed. Python 3.12 baseline 2614 discovery tests passed. Plan revised to cover approved routes, rights, search clocks, late arrivals and incomplete coverage.
Step 1.2 implemented the read-only ResearchDiscoveryService.monitoring API with scoped page progress. Red cases exposed missing page support, malformed dates, an overlapping last page reported as complete and an eager import that violated the existing Discovery entrypoint contract. Fixed all four, including lazy imports without changing the compatibility test. Reran both test_radar modules plus test_standalone_and_deep_research_entrypoints_leave_v2_unloaded, 47 passed. The A2 replay fixture returned four observations with three canonical work identities across both providers. Docs/Architecture/research.md documents the caller contract and recovery. Phase 2 must persist observation IDs across pages and separate confirmed filters from preview identity resolution.
Verification on Python 3.12 with mocked upstreams. pytest test_radar_*.py test_research_discovery_*.py test_arxiv*.py passed 2679 tests, then the final CI pytest phase passed 47 Radar tests including the shared DOI fixture and the character limit. run_local_ci.py --fast --base 2d889eb3534 --jobs 0 passed compile, Ruff and mypy diff ratchets, guards, Bandit and 117 static tests. Its original pytest phase triggered a Hypothesis input generation health check. A single bounded bytes draw preserves the generated vocabulary and lengths, and the same pytest phase passed on rerun without suppressions. Rechecked the HTTP guard, local links and Bandit on six production modules, zero Bandit issues. Used the project Python 3.12 environment, local Ruff and mypy differ from CI pins. Live APIs, scheduled monitoring and persistence are outside this offline phase.
Renumbered from TASK-16929, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed and completed Stage 1 of Docs/superpowers/plans/2026-12-20-research-radar.md. Bounded abstract recovery preserves metadata and provenance. Internal OpenAlex and arXiv preview pages validate exact filters and return replayable, owner-bound progress with explicit incomplete coverage. Stage 2 needs the monitoring ADR and durable recovery.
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
