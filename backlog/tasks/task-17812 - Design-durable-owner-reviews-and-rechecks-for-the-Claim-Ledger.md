---
id: TASK-17812
title: Design durable owner reviews and rechecks for the Claim Ledger
status: Done
labels:
- docs
- architecture
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Phase 2A design for L4–L7 after TASK-17810 and TASK-17811. Review native artifacts, verification, Jobs and exchange before documenting the proposed authority and storage contract. No migrations or runtime changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Map reusable modules and current limits to the Phase 2 requirements.
- [x] #2 Draft and index a proposed ADR and linked storage design covering ownership, lifecycle, replay, concurrency, rechecks and isolation.
- [x] #3 Record a staged verification and rollout plan for both backends and the decisions awaiting owner review.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check. ADR required: yes. ADR path: Docs/ADR/359-workspace-claim-review-authority.md. Durable decisions require a private server authority distinct from client metadata and portable Studio history. Related plan TASK-16534 at af3b9e67d06, Phase 2A. ADRs 335–347 include numbers in open PRs.
Reviewing the Phase 1 baseline 6179d3b5701 against owner checks, source and artifact identity, history projection, Jobs admission and both migration registries. Proposed design will remain unaccepted pending owner review.
Reviewed native workspace saves, source bindings, Studio history, verification units and reports, Media reviews, Jobs receipts, publication and migration registries. Proposed ADR-359 and Docs/Design/research-workspace-claim-review.md reuse native owner checks, the verifier and Jobs while keeping decisions and completion candidates in private ChaCha tables. The proposal requires an explicit first recheck and resets decisions on every new native version.
Verified the ADR index, proposal metadata, 61 local links and anchors, table shapes and both planning references. Python 3.11 could not collect history tests due to itertools.batched. Under project Python 3.12, 37 existing tests passed (233 warnings) covering artifact verification, Studio history exchange and selected restore and private-update behavior on SQLite and PostgreSQL. Documentation only. No changed Python targets for Bandit. Tests for the proposed tables and worker are planned with implementation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Drafted and indexed ADR-359 and the Phase 2A owner review storage design. Documented reuse, scoped identity, atomic decisions, recheck recovery, migration and rollout gates. Owner acceptance is pending before schema changes.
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
