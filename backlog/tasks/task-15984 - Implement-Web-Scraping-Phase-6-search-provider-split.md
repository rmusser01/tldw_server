---
id: TASK-15984
title: Implement Web Scraping Phase 6 search provider split
status: Done
labels:
- web-scraping
- refactor
dependencies:
- TASK-15983
references:
- Docs/superpowers/specs/2026-11-29-web-scraping-phase-6-search-provider-split-design.md
- Docs/superpowers/plans/2026-11-29-web-scraping-phase-6-search-provider-split.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Execute the approved staged live WebSearch provider and workflow split. Preserve public behavior and shared outbound safeguards. The RAG double-parse fix, parallel legacy WebSearch, and canonical scraper and analyzer are out of scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the generated inventory and offline API and analyzer handoff evidence on the implementation baseline before moving production code.
- [x] #2 Move the live providers with their request, parser, configuration and egress contracts and pass each reviewed checkpoint.
- [x] #3 Move search workflow and dispatch while retaining facade exports and preserving crawler, scraper, preflight and RAG source.
- [x] #4 Verify consumers, dependency layering, import inventory, lint, and scoped Bandit; independently review the final branch.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no new ADR. Implement the approved refactor architecture; ADR-090 and ADR-105 are unchanged. Immutable execution dev baseline: 37c94bba522a6a2c0833bdb0c3671abf2fc4dd74. Plan: Docs/superpowers/plans/2026-11-29-web-scraping-phase-6-search-provider-split.md.
Stage 1: pinned dev already had a correct import inventory. Added and independently reviewed offline raw/aggregate route, analyzer handoff, snippet fallback, parser and cancellation fixtures in 3ed8558d18. 30 compatibility/budget, 2 route, 23 other offline (11 existing manual skips), and 1 exact inventory check passed. No application edits.
Stage 2: Kagi and the one lazy shared config/policy owner moved in 4d9947a678; exact public signature annotations restored and covered in 9a46775289. 164 offline/static checks plus 10 covering follow-up tests, exact inventory, cold imports, staged hooks, and matched Bandit baseline. Independent review passed after the signature correction.
Stage 3: all remaining provider checkpoints passed independent review (b81bcfb69b, d6259bb7cf, dbf9518a78, 3bfff43e4d, de4c68143e plus 4chan parity fixes a17dcb31b0 and afbd5869b7). Verified provider wire shapes, exact Searx scope, seven call-time env reads moved without broadening, 4chan archive and failure behavior, staged hooks and inventories. Compared all 39 public facade signatures with pinned dev; exact match.
Stage 4: search dispatch and workflow moved in 39613a3aa4, with identity re-exports, 39 matching public signatures, both cold import orders, canonical scraper call, and exact size limit. 575 scoped and 262 defensive checks, 2 real route cases, final endpoint and inventory checks, scoped scans and hooks passed; independently reviewed. Pinned diff has no legacy, preflight, orchestration, RAG, or Research endpoint source changes.
Stage 5: live README and final verification at 2bed042952; whole-branch spec PASS and quality APPROVED. The review's only finding was stale architecture documentation, updated and independently re-reviewed at 85579b6ac5. Final scoped test receipts: 916 provider/route/defensive/consumer passes, 197 additional Phase 4 consumer passes, and 4 Backlog format passes (1,117 total); 11 manual credential-dependent placeholders skipped, 10 live smoke cases excluded. Repeated 8 offline endpoint cases and exact inventory after import formatting, and 6 focused controller checks on the final documentation revision. Exact inventory, shard coverage, Backlog IDs and formatting, staged hooks, 39 signatures, and protected-source comparison passed. Touched production Ruff clean with no new diagnostics; Bandit matched the three baseline LOW findings. Full repository, live providers, and hosted CI not run.
Renumbered from TASK-15854 during the Phase 6 rebase because dev already uses the original ID.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved ten live WebSearch provider adapters and parsers, dispatch, and workflow to dedicated owners. The existing facade stays importable with matching callable signatures and unchanged caller wiring. The canonical article scraper and pre-scrape analyzer handoff, parallel legacy WebSearch, and RAG remain unchanged. Kept egress policies and limits, including Searx's exact scope. Verified locally and independently reviewed; no commit was pushed and no PR or merge was created.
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
