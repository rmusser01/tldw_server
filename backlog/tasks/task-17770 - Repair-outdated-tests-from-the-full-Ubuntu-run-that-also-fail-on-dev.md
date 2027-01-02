---
id: TASK-17770
title: Repair outdated tests from the full Ubuntu run that also fail on dev
status: In Progress
labels:
- tests
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitHub run 50977813413 and a local comparison showed 169 test ids failing on unmodified dev. No required check runs these suites. Repair the tests whose cause is confirmed as outdated and that no open PR covers; report product bugs without changing product code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every listed id is sorted into outdated test, product bug, local environment or flaky with a one-line cause
- [x] #2 Repaired tests follow the current intended behaviour, with no test weakened, skipped or deleted and no ceiling raised
- [x] #3 The in-app MCP test tree starts without a command-line workaround
- [x] #4 Each repaired file fails before and passes after on the same dev base
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Test and harness repairs only; no product behaviour, contract, schema or storage change.

Repaired 53 of the 169 ids, the in-app MCP tree start-up (root conftest loads the app package first) and three outdated MCP tests. 93 ids are left to open PRs, 20 fail only without cached tokenizer files, and 3 are product issues reported without a change: host terminal access by single-user mode, double chat request serialization, and three layering edges.

Evidence: 52 of the 53 ids pass; the endpoint patch ratchet still needs the slides change in PR 5939. Changed test files: 1549 passed, 21 failed under run_local_ci.py --fast; 1092 passed, 22 failed, 1 error in a second run of the 33 middleware files. The 15 shared failures are 12 workspace note edits (PR 5891), 2 stale workspace upsert fakes that fail on dev too, and 1 worker start limit. In-app MCP tree: 4891 passed, 21 failed, from an import error. Ruff, mypy, shard, suppression and static lint gates pass; Bandit findings are unchanged at 20.
Follow-up 2026-12-23: three references in test_conversation_enrichment_operation_lifecycle.py now read get_recent_tagging_messages from message_store, where 1702f9c8f6b left it. Before: 3 failed on SQLite. After: the whole file passes on SQLite and PostgreSQL (33).
Correction 2026-12-23: 92 ids are left to open PRs and 4 are product issues. test_functions_stay_under_their_ceilings stays red after PRs 5970 and 5939, because five oversize functions have no PR.
Rebase 2026-12-28 onto dev e171d6c047d: the counts above describe the earlier base. Dev has since repaired the chat grammar constructor test, the v77 companion upgrade test and the v66 semantic migration tests itself, so the edits to those three files were dropped. The changed test files give 1309 passed and 1 failed without PostgreSQL. The tests skipped there give 635 passed and 12 failed on a private PostgreSQL 18. Files edited after those runs were rerun and pass. The 12 are the workspace note edits (PR 5891). The other failure compares two MCP user guides that differ on dev. test_endpoint_patches_do_not_grow stays red after PR 5939: this change clears watchlists, vn_assets and chat_documents, but slides and 17 more endpoint modules are over their ceilings on dev. The function size ratchet has also grown on dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Repaired the outdated tests that dev had not repaired itself by 2026-12-28 (53 ids before that), three MCP tests and the enrichment lifecycle tests, and made the in-app MCP tree start. 92 ids are left to open PRs, 20 need cached tokenizer files, 4 are reported product issues. No product code or ceiling changed.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
