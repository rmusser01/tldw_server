---
id: TASK-16917
title: 'Wave 12c: transactional outbox updates and conversation Sync'
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement decisions 51 and 52, Wave 12c-A and 12c-B for conversation upserts in Docs/Development/2026-11-12-ux-burndown/wave12b-12c-scope.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both upgrade paths retain outbox data, ordering and owner policies
- [x] #2 Updates are idempotent and publish only for existing applied history in the selected dataset
- [x] #3 Global conversation patches, tags and clustering enqueue transactionally; workspace, document and unselected chats do not publish
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. New durable update kind with no enrollment by update; extends ADR-034 and preserves ADR-312. Plan: IMPLEMENTATION_PLAN_wave12c_chat_updates.md. Integrate tested #5917 and #5915 source dependencies locally only.
Plan: IMPLEMENTATION_PLAN_wave12c_chat_updates.md. ADR required: yes, extend the outbox operation contract while retaining ADR-034 and ADR-312 selection and owner guards. Integrate dependencies #5917 and #5915 locally only.
ADR-351 proposed: Docs/ADR/351-sync-outbox-applied-updates.md. Local integration ca31e65e803c. Initial update RED 5 failures, GREEN 5; initial drain 76 SQLite and 15 PG contracts passed before generation change. Follow-up RED reproduced three failures: a completion and PATCH lost intent in both orderings and another dataset sharing a chat id was not excluded. Preserve create intent and edit generation, guard settlement and retry acknowledgements, recheck the owner dataset. Integrated reruns pending.
Generation guard verified. SQLite v104/PostgreSQL v110: 53 migration/structure/selected catalog checks and 8 installed outbox cases pass incl rollback, RLS and high water. Store: SQLite 40 and targeted PostgreSQL 7 then 3 checks (overlap). Drain: SQLite 80 plus 7 follow-up incl 2 new privacy cases; PG 15; device hooks and scheduled sweep 71 pass. No implicit enrollment on updates; a completion can promote an update to create. Fresh edits replace failed edits, including promoted creates. Device wins on a prior whole-row replacement. Profile arming 83, PATCH 14 and previous regressions 38, enrichment 14 plus 5 focused pass. Keyword recovery RED 3 failures, GREEN 33 passed including private original eligibility, retry, repair. Counts overlap. No external provider or native inference.
Final review reproduced two unsafe outcomes (2 failed, 2 controls passed). Recheck peer dataset history after freezing the payload; wait for the applied head before settling an edit behind a deletion. 84 SQLite drain cases passed. Separate isolated PostgreSQL two-session regression passed: another dataset enrolled, pushed and projected during the read without leaking the new value to the first dataset. The 14 PATCH integration cases passed again on both backends; 14 selected writer checks also passed. No skipped tests in those runs. Compiled all 28 changed Python files; Ruff (28) and mypy (13 eligible) ratchets report zero new findings. Shard coverage zero new uncovered files. Bandit exit 1, 978 test assertions plus 5 identical inherited non-assert findings (two B608 and three B105), zero scan errors. No external provider calls or native UAT. Local integration uses dev ea41bb23bd47 plus #5917 and #5915. Dev subsequently advanced to 8a6cbe10c831 and both prerequisite branches have conflicts. This is not verification against that later dev.
Final PostgreSQL drain selection passed 15 cases (both storage arrangements); separate new peer projection case also passed. Pre-commit corrected the ADR trailing newline. TASK-16917 covers local Wave 12c-A/B only; remaining 12c-C/D writers and integrating the updated prerequisite branches are separate. No hosted qualification of this local branch.
ADR required: yes, Docs/ADR/377-sync-outbox-applied-updates.md. Durable update intent and generation-guarded settlement extend the Sync outbox contract. Renumbered the proposed ADR and appended SQLite 104 to 105 and PostgreSQL 110 to 111 after the message metadata indexes. Six upgrade checks failed on pre-integration dev. Integrated #5915 and the #5917 conflict resolution, retaining product filtering and current Notes stores. The mypy ratchet found one return of an untyped rowcount comparison; convert rowcount to int as in record_attempt. Final combined database checks pending.
Final integration 2027-01-01 (fea644770c2): dev 323a4a63313 plus #5915 1aa5bd5c1b3 and #5917 b757164e3e8. SQLite 105 and PostgreSQL 111, proposed ADR-377 supersede pre-integration numbers. Python 3.12, mandatory official isolated PostgreSQL fixtures, no Docker changes. Final test groups: 104 passed (6 upgrades, 33 structure pins, 10 earlier outbox migrations, 14 PATCH, 16 PostgreSQL drain, 5 catalog reconciliation and 20 store cases); 255 passed (83 arming, 34 enrichment, 4 Notes recovery, 49 conversation search and 85 drain). No failures, errors or skips. The earlier 79-case selection overlaps, excluded from these counts. Across the combined diff Ruff 43 and mypy 21 files had zero new findings, backlog ID and shard guards passed. Pre-commit passed. Bandit raw exit 1: 1829 test assertions vs 1500 on dev, five unchanged non-assert findings and zero scan errors. No native UAT or real provider requests. Draft depends on #5915 and #5917; Wave 12c-C/D and hosted qualification are separate.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added SQLite 104 to 105 and PostgreSQL 110 to 111 upgrades preserving pending and failed work, sequence high water, message metadata lookup and owner isolation. Global conversation changes update applied history without enrolling unseen chats. Settlement compares kind and generation to retain edits made in flight. Includes Notes keyword recovery, tags, clustering, tests, ADR-377 proposal and D7 documentation.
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
