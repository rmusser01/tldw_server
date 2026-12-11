---
id: TASK-16180
title: Support migration of SillyTavern scenes in the WebUI
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the approved migration review in the roleplay picker, character workspace, World Books importer and scene review. Preserve conversation continuity using the existing import and history contracts. Coordinate by leaving the chat menu layout untouched.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Review imported rules and embedded lore before activation
- [ ] #2 Preview and import supported conversation history with explicit player and AI mapping
- [ ] #3 Make migration discoverable in roleplay and disclose prompt placement and scope
- [ ] #4 Verify workflow, document limitations and record regression checks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design baseline dev 2c529961e2. ADR-138 governs declared fidelity and branching. No new persistence format or public API proposed.
World Info import now requires review of changed matching behavior and preserves inactive rules. Reviewed SQLite persistence and the World Books regression suites. The transcript flow uses an optional native setup on the existing import request, including the player name. No new database schema is required.
Native continuation now retains the player name and selected reply on reopen and fork. The final SQLite import suite passed 138 tests. Python 3.12 reproduced the previous exact OpenAPI fingerprint, isolated three migration-specific schema changes, and passed the current drift gate. The canonical path union incorporates seven unrelated routes already present on dev. Production Bandit had zero findings; two existing fixture-only B105 findings predate this change.
Card preview and reviewed transcript import are reachable from Chat and Characters. The shared queue captures the verified owner on review, including retry. Tracked character guidance distinguishes scene draft settings from the saved prompt. Validated the phone-sized picker and transcript handoff in Chromium with synthetic network fixtures. Verified focused UI regressions, drawer identity and workspace profile.
At dev 99212859ba the combined UI suite passed 244/244 and backend suite passed 266/266. Found an existing disposable PostgreSQL audit cluster: all 171 official PostgreSQL integration cases passed with no skips. Updated the drawer test to observe each button while asynchronous scene loading finishes; both user-facing enabled-state assertions remain in place. Verified the API fingerprint and route union with the canonical Python 3.12 exporter.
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
