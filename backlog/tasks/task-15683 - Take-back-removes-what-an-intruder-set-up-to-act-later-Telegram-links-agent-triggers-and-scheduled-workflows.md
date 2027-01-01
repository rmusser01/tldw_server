---
id: TASK-15683
title: 'Take-back removes what an intruder set up to act later: Telegram links, agent
  triggers and scheduled workflows'
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15679
- TASK-15851
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An account take-back (TASK-15679) restores the previous address, voids the password, ends sessions, suspends recent API keys and removes recent SSO links. It leaves in place the things an intruder could have set up to keep acting for the account without a credential: Telegram links, ACP agent triggers and scheduled workflows. They are refused while the account is locked but act again after the unlock. Build with the background pause (PR 4 of the session feature), which already has to find this work in order to pause it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Whether a plain unlock does the same is decided with the owner and recorded in ADR 104
- [x] #2 ADR 104 known limits are updated to match
- [x] #3 On a take-back, the account's workflow schedules, scheduled-task definitions and agent triggers are paused whatever their age, its active workflow runs are cancelled, and Telegram links, share links, workspace shares and prototype collaborators made inside the take-back window are removed or revoked and its pending webhook retries dropped, proven by tests on SQLite and PostgreSQL
- [x] #4 The owner is told what was removed by an inbox notification, and the removal is audited
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found by the whole-branch review of the account-lock follow-up PR: a prototype workspace's private link keeps handing out external-collaborator session tokens for a locked account (sharing.py public_prototype_session_exchange), and those tokens keep working without a lock check (Prototype_Workspaces/access.py decode_session_token checks signature and expiry); the sweep should consider share links and shared actors created in the window. The review also named prototype preview grants and OAuth connector links: no server route consumes a preview grant except the owner-authenticated renew, and the connector routes check the lock, so neither was confirmed.
2026-11-29: criteria 1 and 2 reworded (they are now the last two; the plain-unlock decision is 1 and the ADR limits are 2). The first: the owner decided on 2026-11-28 that a take-back pauses every automation whatever its age and revokes the links and collaborators made in its window; workspace shares and active workflow runs were added on 2026-11-29 as the same class. The second: the unlock mail is sent before the link is redeemed and cannot list what was paused, so the owner is told in the inbox and the security page's take-back notice points there. Prototype collaborators exist only on SQLite stores: the prototype workspace tables are never created on PostgreSQL.
2026-11-30: built as PR 4b of the session feature. Not swept and filed as TASK-15893: share links to single chat conversations (the notice tells the owner to check them), per-user evaluation webhooks, claims-monitoring delivery settings, organisation invites, self-monitoring rules; also a notice for a take-back that does not finish. The workflow webhook retry worker on a PostgreSQL content database is TASK-15894: this task repaired only the retry list the sweep reads. Bandit is not installed locally; ruff's S rules (its port of Bandit) on the 11 application files this change touches report nothing on a line it added or changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A take-back now sweeps the account under its lock, before the address is restored (core/AuthNZ/take_back_sweep.py): it pauses every workflow schedule, scheduled task and agent trigger whatever its age, cancels the active workflow runs, removes the Telegram links and revokes the share links, workspace shares and prototype collaborators made since its window opened, and drops the pending webhook retries. Each kind runs on its own with 20 seconds; a step that fails or stalls is named in the notice and the audit event and never fails the take-back. The owner gets one inbox notification (kind account_taken_back) and the unlock audit event carries the same. A plain unlock sweeps nothing (owner decision of 2026-11-28, ADR 104). Public share links and prototype collaborator tokens of a locked or deactivated owner are refused.
Tests: local runs, because CI on a PR to dev runs no tests (ADR-106): tests/AuthNZ_SQLite 776 passed (39 more than dev); the PostgreSQL lock module with tests/AuthNZ/integration/test_auth_* 165 passed; tests/Notifications with the sweep file 478 passed; before the last rebases, tests/Sharing, PrototypeWorkspaces, Notifications, Workflows, Agent_Client_Protocol, Meetings, AuthNZ_Federation and Telegram 4446 passed and 39 other test files that name what the change touches 453 passed; the sessions page test 29 passed. 13 tests fail in those other files and in tests/lint, the same 13 that fail on plain dev (TASK-15887 fixes them).
Documentation: ADR 104 (the sweep, Not swept, Known limits), the session design document, the AuthNZ API guide, the CHANGELOG.
Known skips: the notice's rendering in the WebUI was not checked in a browser; the live check ran before the review fix rounds. Follow-ups TASK-15893 and TASK-15894.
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
