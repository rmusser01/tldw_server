---
id: TASK-16514
title: RPG - Resolve dev conflicts and task collisions for the gameplay draft
status: Done
labels:
- rpg
- integration
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The PR merge preview with dev at 6823eadb143 found competing OpenAPI fingerprints and updates to the PostgreSQL search test fixture. RPG task IDs 16471, 16474 and 16476 now collide with dev. Preserve both sets of work and update RPG references.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Merge dev into the RPG branch, regenerate the contract and verify the shared fixture.
- [x] #2 Use backlog-py to renumber the conflicting RPG tasks, fix references and check unique IDs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no new rule. Preserve the RPG proposals in Docs/ADR/345-rpg-session-continuation.md, Docs/ADR/346-rpg-roleplay-link.md and Docs/ADR/347-rpg-explicit-party-projection.md.
PR https://github.com/rmusser01/tldw_server/pull/5832 is a draft with auto-merge off. Integrating dev at 681cfa9523d on the topic branch. Review and verification plan in Docs/superpowers/plans/2026-12-15-rpg-gameplay.md.
Merged dev 681cfa9523d locally on the draft branch. Retained its PostgreSQL search fixture. Regenerated the combined OpenAPI fingerprint and confirmed the 2402 paths and 3645 schemas with the drift check. Renumbered three RPG tasks through backlog-py and validated the dependency edges, task format, ID uniqueness and whitespace. The 392-test run passed after TASK-16518. Bandit on the added Python lines found test assertions and two synthetic gameplay data fields named secret. No production findings. PR https://github.com/rmusser01/tldw_server/pull/5832.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved both merge conflicts, retained both sets of task records and updated gameplay references. No API routes or established ADR decisions were discarded.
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
