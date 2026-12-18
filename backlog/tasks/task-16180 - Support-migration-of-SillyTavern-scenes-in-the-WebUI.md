---
id: TASK-16180
title: Support migration of SillyTavern scenes in the WebUI
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the approved migration review in the roleplay picker, character workspace, World Books importer and scene review. Preserve conversation continuity using the existing import and history contracts. Coordinate by leaving the chat menu layout untouched.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review imported rules and embedded lore before activation
- [x] #2 Preview and import supported conversation history with explicit player and AI mapping
- [x] #3 Make migration discoverable in roleplay and disclose prompt placement and scope
- [x] #4 Verify workflow, document limitations and record regression checks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design baseline dev 2c529961e2. ADR-138 governs declared fidelity and branching. No new persistence format or public API proposed.
World Info import now requires review of changed matching behavior and preserves inactive rules. Reviewed SQLite persistence and the World Books regression suites. The transcript flow uses an optional native setup on the existing import request, including the player name. No new database schema is required.
Native continuation now retains the player name and selected reply on reopen and fork. The final SQLite import suite passed 138 tests. Python 3.12 reproduced the previous exact OpenAPI fingerprint, isolated three migration-specific schema changes, and passed the current drift gate. The canonical path union incorporates seven unrelated routes already present on dev. Production Bandit had zero findings; two existing fixture-only B105 findings predate this change.
Card preview and reviewed transcript import are reachable from Chat and Characters. The shared queue captures the verified owner on review, including retry. Tracked character guidance distinguishes scene draft settings from the saved prompt. Validated the phone-sized picker and transcript handoff in Chromium with synthetic network fixtures. Verified focused UI regressions, drawer identity and workspace profile.
At dev 99212859ba the combined UI suite passed 244/244 and backend suite passed 266/266. Found an existing disposable PostgreSQL audit cluster: all 171 official PostgreSQL integration cases passed with no skips. Updated the drawer test to observe each button while asynchronous scene loading finishes; both user-facing enabled-state assertions remain in place. Verified the API fingerprint and route union with the canonical Python 3.12 exporter.
Final local branch based on dev 084196722f. UI: combined regression run 244/244 and full CharactersManager first-use suite 107/107. Backend: 266/266 SQLite and unit regressions and 171/171 PostgreSQL imports, with 40 additional targeted native round-trip and continuation checks against the final dev storage change. Real Chromium at 390 px and 1440 px used synthetic HTTP responses; the saved completions in the native database tests used a stubbed model. Changed WebUI entry points type-checked, no new ESLint findings in 49 changed TS files, no production Bandit findings, canonical OpenAPI fingerprint and path union matched, and UI guide links and mirrored docs were checked. No known test skips in the verified database runs. Full repository test suite and real-device/user study were outside this focused check.
Draft PR https://github.com/rmusser01/tldw_server/pull/4626 targets dev. After rebasing onto df8adaacd0, the Python 3.12 OpenAPI fingerprint and path union both matched.
Subtasks TASK-16180.1 through TASK-16180.4 cover the rewritten chat menu, combined PNG and lore review, player persona binding, and a return-visit study. TASK-16180.5 through TASK-16180.9 cover group migration, attachments, regex rules, quick replies, and settings or extension compatibility. These are follow-ups to the shipped one-to-one import scope.
Rebased #4626 onto 4a85cf4ae9. Regenerated the combined fingerprint and verified all 2,305 paths. Reviewed one-to-one transcript identity, retry IDs, saved player names, branch selection and loss disclosures. All 437 backend tests passed, plus 348 UI tests after deduplicating React in the test environment. Corrected two lint findings, reran 58 player, history and fork cases, and confirmed no new Ruff or Bandit findings beyond test assertions. The 32 open criteria are in 14 separate follow-up tasks. TASK-16180 itself is complete. Land before #5040.
Rebased #4626 on dev 121f3a9aaf. Verified that replay differs from the merge result only in the regenerated API fingerprint. The export adds imported role-play setup and the expected user check for character import. The path and drift checks passed. All 437 backend tests, 348 UI tests and the WebUI type check passed. The 49 linted files had no errors and no additional warnings over the prior revisions. No new Ruff or Bandit findings beyond test assertions. Keep the player persona work in #5040 separate until this migration lands.
Integrated dev 6272220afb into #4626 without rewriting the shared parent of #5040. A saved chat with an imported player, an inert embedded book and a saved mood map initially failed the extension guard. Verified that projection uses the frozen name and owned mood map without injecting dormant lore. Preserved the current scene controls and behavior selector. Passed all 735 backend cases on SQLite and PostgreSQL, including history, import, native forks, emotes and card interchange. All 350 UI tests in 19 suites passed, with type checking, ESLint, API drift, compilation and no added Ruff or non-assert Bandit findings. Separate persona pin work remains on #5040. The existing saved behavior rules still apply.
Reconciled #4626 with dev 22dfbd96c3. Kept the Character & scene sheet, No character selection, draft guard and Saved setups toggle. Restored migration entry, player role and optional scene review. The drawer, scene ownership, identity, role-play preview, scene and chat recovery suites passed. Three picker cases initially expected the old Personas tab. After updating the accessible label, all 131 picker, transcript, preview and World Info checks passed. 25 backend cases passed including SQLite and PostgreSQL. Targeted TypeScript, API drift and the lint comparison passed. Bandit had no application findings.
Refreshed #4626 on dev 394d76138b after the Watchlists API change. Only the generated fingerprint conflicted. Python 3.12 OpenAPI drift and route checks passed for 2392 paths and 3618 schemas. Previous required CI passed before this refresh.
PR #4626 CI review. Assigned player name and saved conversation tests to the three full-suite matrices. The coverage guard caught the missing module before the edit. With #5114 there are no new omissions, and all 16 selected tests including both workflow ownership checks passed. No runtime change or new policy under ADR-096.
PR #4626 had three new type diagnostics under the proposed #5125 checks. Type the template callback and narrow the original player name and chat ID so validation still inspects the untrimmed input and names containing template tokens stay literal. All 294 import and preset checks passed with SQLite and PostgreSQL. The incoming #5125 checks passed on Python 3.12 with mypy 1.20.1 and Ruff 0.15.10. Bandit was clean on the correction. No architecture decision changes.
PR #4626 review. Removed two redundant TRY003 exceptions from the conversation ID conflict paths. Python syntax and positions are unchanged. The incoming guard failed twice before and passed afterward. All 291 migration and player name tests passed, including PostgreSQL ownership, conflicts and rollback. Ruff and Bandit passed on the module. No architecture change.
Integrated dev 7c8a9766b77 into draft #4626 without rewriting the shared commits with #5040. The generated conflict was limited to the OpenAPI fingerprint. Independent export comparison showed only the character import parameter, ChatImportRequest and ImportedRoleplaySetup. Both API drift checks passed. A preview test still expected Character after the migration renamed the row AI plays. Kept its layout and long name assertions. All 382 UI and 440 backend tests passed after the correction. Shared UI ESLint reported warnings only. Combined comparison with #4657 and #4673 found no new Ruff, mypy or non-assert Bandit findings. ADR-069 covers contract regeneration.
Integrated dev 96d45727aff into #4626, preserving the existing history preparation helper, literal durable messages and saved player substitution for character history. Verified the OpenAPI fingerprint and path union. The first 684-case run passed 682, with two failures because a test omitted selected_durable. Expanded it to cover both contracts. All 56 player-name and history cases passed. An explicit assistant_startup argument removed the new mypy error introduced by the import initializer. All 442 creation, provenance and error handling tests passed and mypy found no new issues across 17 modules. Ruff passed. Bandit reported test assertions only.
PR #4626 integration on 55b9e6e47c1 preserves both histories. Regenerated the OpenAPI fingerprint and verified it and the path union. Reduced two stale no-explicit-any counts to their measured levels (5 to 3 and 7 to 5). The shared UI lint check covered 6,974 files with zero failures. Of 384 checks in 19 UI suites, 381 passed together and three Manager tests timed out. All three passed unchanged in isolation with their original limits. No production code changed during conflict resolution.
PR #4626 integrated dev 72b93229695 after ACP usage landed. The only conflict was the generated fingerprint. Regenerated it and verified both the hash and path union. Passed all 384 UI and 443 backend tests including PostgreSQL. Bandit only flagged test assertions and test constants. No manual production change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented and verified the SillyTavern migration workflow in the WebUI. Players can review and save cards in Chat, convert lore conservatively in World Books, and map a one-to-one JSONL export to a native saved chat that resumes at the selected reply. Names and alternate branches survive reopen and fork. The shared card queue and transcript import are scoped to the verified account. The chat menu bar, general composer layout and their tests were left untouched. The migration guide covers held or skipped rules, unsupported extensions, multi-speaker limits, prompt placement, and how to trash an imported copy. No external model or human participant was used.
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
