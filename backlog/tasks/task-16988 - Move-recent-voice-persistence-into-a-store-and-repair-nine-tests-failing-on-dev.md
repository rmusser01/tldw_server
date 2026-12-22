---
id: TASK-16988
title: Move recent voice persistence into a store and repair nine tests failing on
  dev
status: In Progress
labels:
- tests
- chachanotes
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Nine tests fail on unmodified dev, beyond those in TASK-16987. Recent merges put four voice methods on CharactersRAGDB and one delegated message count above the reviewed ceilings. A guarded attachments route was never added to the expected-user route inventory. Six reopen-repair cases damage a database after its one-time repair is recorded, so they no longer exercise the repair. The version 31 upgrade test lets newer independent repairs run before the upgrade.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The four voice methods live in a chacha store and no surface ceiling is raised
- [x] #2 The attachments route is in the expected-user inventory and is guarded first
- [x] #3 The reopen-repair cases exercise a database whose repair has not been recorded, on SQLite and PostgreSQL
- [x] #4 The version 31 test seeds only version 31 and then upgrades through normal start-up
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This continues the existing ChaCha store extraction (TASK-13950.22) and changes no contract. No open PR covered these tests on 2026-12-21. Merging PR 5860 lowers the delegated count but still leaves the surface test failing.
Opened as draft PR 5956. The nine tests, 237 other voice tests, 8 PostgreSQL voice tests and 6 PostgreSQL reopen cases pass.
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
