---
id: TASK-16449
title: Qualify Buddy emotes in browsers and close out strict fork recovery
status: Done
labels:
- persona-visuals
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up TASK-16415 and TASK-16432. Exercise saved emote reactions and edited strict forks on both clients, evaluate legacy recovery, reconcile the two stale pack tasks and issue 1787, then plan the shell adapter and provider tool separately.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run shared emote and edit/fork browser coverage on WebUI and extension Options.
- [x] #2 Evaluate and document safe recovery for already-invalid emote offsets with regression evidence.
- [x] #3 Reconcile TASK-15721.3225, TASK-15721.3218.1 and the Buddy animation tracker against merged evidence.
- [x] #4 Publish separate implementation plans for a Persona shell adapter and a scoped set_visual_state tool, with ADR assessments.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no for qualification and closeout. Docs/ADR/049-chat-history-selection-ownership.md, Docs/ADR/050-native-chat-fork-storage-lifecycle.md and Docs/ADR/149-persona-video-packs-require-reviewed-raster-fallback.md govern. Provider admission requires a separate decision before implementation.
Verified on dev 4e4c23f11a. Closed TASK-15721.3225 and TASK-15721.3218.1 against the merge commits for #4128 and #4578. Reconciled https://github.com/rmusser01/tldw_server/issues/1787 with 13 art-ready starters and reviewed imports. Kept the question of reverse Codex ZIP export open. Reproduced the leaf-first fallback depth bypass in test_persona_visuals_core.py, fixed depth checks in visuals.py and verified both key orders plus a valid shared eight-state chain. No policy or migration change.
Docs/Code_Documentation/Buddy_Legacy_Emote_Recovery.md and test_native_forks_h2_api.py cover explicit owner recovery and a safe earlier fork for untrusted original text. No backfill. Real Chromium ran apps/extension/tests/e2e/buddy-emotes.spec.ts twice on each surface using tldw_Server_API/tests/Chat/buddy_emote_browser.py. Both WebUI and extension Options verified the fresh expression, two UTF-16 cues, the shortened reply and the strict fork receipt, including reload checks. Synthetic credentials, provider and artwork with a disposable SQLite database. The browser exercises saved Roleplay. Native streaming is covered separately by integration and mounted tests.
Docs/superpowers/plans/2026-12-14-persona-shell-character-emotes.md depends on a verified conversation link. ADR required: no for that bounded client adapter, reassess if a new server link is needed. Docs/superpowers/plans/2026-12-14-scoped-set-visual-state.md requires a provider admission ADR before implementation. Neither feature is enabled by this task.
Final verification on dev 4e4c23f11a plus these changes. Python matrix 505 passed, 1 expected skip, 175 warnings, exit 0. A targeted rerun with skip reasons confirmed the SQLite connection lifetime test passes on SQLite and skips on PostgreSQL. UI 278 passed. Chromium 4 passed across two repeats on both surfaces. Extension build, strict MkDocs, local document links, Ruff, fixture Black, Playwright ESLint and Prettier passed. ESLint printed the pages-directory advisory. Bandit found only 154 B101 assertions in tests, zero production findings or scan errors.
PR #5358 review follow-up. Confirm the browser fixture cannot select a configured content database, explicitly isolate and close the test store, verify both clients, and check the final CI head. Qodo reported exhausted credits. The requester waived the local human summary for #5358.
https://github.com/rmusser01/tldw_server/pull/5358. Reproduced the shared backend lookup with a failing stub before fixing it. The loopback fixture now injects a private SQLite backend and closes it on shutdown. Check for transient replay on initial child render before reloading. A 17.9s cold WebUI compile exceeded the initial navigation budget, so first WebUI navigation now uses the same 75s startup allowance as input readiness. Interaction and suite deadlines are unchanged. Final tests passed 8 Python cases and all 4 repeated Chromium runs after server restart with a 16.8s cold compile. Ruff, Black, Prettier and ESLint passed. Bandit reported only 4 B101 test assertions, no errors. Superpowers independent re-review cleared both findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Qualified saved character emotes and strict forks on both clients, documented legacy owner recovery, corrected order-dependent fallback depth, reconciled the release records and #1787, and wrote the two deferred plans. Reverse Codex ZIP export remains an open scope question.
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
