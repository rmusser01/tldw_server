---
id: TASK-15699
title: Show and undo the account lock in admin-ui
status: Done
labels:
- authnz
- admin-ui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ServerAdminPage shows Locked and Unlock (TASK-15698); the standalone admin-ui users list and detail pages show nothing about a lock.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 admin-ui's users list shows locked accounts
- [x] #2 admin-ui unlocks an account through POST /api/v1/admin/users/{user_id}/security-unlock with its privileged-action dialog
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The users list of admin-ui shows a Locked badge on a security-locked account (the list answer's security_locked_at) and an Unlock account action that goes through the privileged-action dialog and calls POST /admin/users/{id}/security-unlock with the audit reason and the administrator's password. unlocked: false gets an info notice, a failure an error notice. The user detail page is not changed.
Tests: admin-ui app/users/__tests__/page.test.tsx, five new tests. Local runs (CI on a pull request to dev runs no test suite). Full runs on dev 35f50512d5: tests/AuthNZ_SQLite 805 passed; PostgreSQL, every test file that uses the changed fixture (tests/AuthNZ/integration, tests/AuthNZ_Postgres and 12 files elsewhere) 1208 passed and 27 skipped, the two skipped Claims files 57 passed with RUN_JOBS=1, tests/Jobs 4146 passed, tests/MCP_unified and tests/Resource_Governance 1624 passed; AuthNZ unit, Admin and Utils 5953 passed, with 6 failures and 1 error that are dev's own; lint, Docs and the Backlog format ratchet 808 passed; frontend: shared UI 11096 passed, web app 37825 passed, admin-ui 800 passed, and every failing frontend test also fails on plain dev (compared by name). After the rebase onto dev bed3886c14: the Python tests this change touches 93 passed on SQLite and 71 on PostgreSQL (the lock module among them); lint and Docs 806 passed, with 2 ratchet failures that plain dev has too; the frontend test files this change touches and the Settings and Admin folders pass, except two timing-sensitive files that fail under machine load and pass 6 of 6 on plain dev and on the branch when run alternately. The pull request lists every run.
Documentation: ADR 104 (the WebUI section and Known limits), the CHANGELOG.
Known skips: not checked in a browser or with a screen reader (focus on the link page, the announcement of the keys section's status line, a password manager picking up the Account email field); a clean-install verify:openapi was not reproduced. Bandit is not installed locally; ruff's S rules on the touched application files report nothing on a line this change added or changed. Follow-up TASK-15976.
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
