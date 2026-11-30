---
id: TASK-15683
title: 'Take-back removes what an intruder set up to act later: Telegram links, agent
  triggers and scheduled workflows'
status: To Do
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
- [ ] #1 Whether a plain unlock does the same is decided with the owner and recorded in ADR 104
- [ ] #2 ADR 104 known limits are updated to match
- [ ] #3 On a take-back, the account's workflow schedules, scheduled-task definitions and agent triggers are paused whatever their age, its active workflow runs are cancelled, and Telegram links, share links, workspace shares and prototype collaborators made inside the take-back window are removed or revoked and its pending webhook retries dropped, proven by tests on SQLite and PostgreSQL
- [ ] #4 The owner is told what was removed by an inbox notification, and the removal is audited
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found by the whole-branch review of the account-lock follow-up PR: a prototype workspace's private link keeps handing out external-collaborator session tokens for a locked account (sharing.py public_prototype_session_exchange), and those tokens keep working without a lock check (Prototype_Workspaces/access.py decode_session_token checks signature and expiry); the sweep should consider share links and shared actors created in the window. The review also named prototype preview grants and OAuth connector links: no server route consumes a preview grant except the owner-authenticated renew, and the connector routes check the lock, so neither was confirmed.
2026-11-29: criteria 1 and 2 reworded (they are now the last two; the plain-unlock decision is 1 and the ADR limits are 2). The first: the owner decided on 2026-11-28 that a take-back pauses every automation whatever its age and revokes the links and collaborators made in its window; workspace shares and active workflow runs were added on 2026-11-29 as the same class. The second: the unlock mail is sent before the link is redeemed and cannot list what was paused, so the owner is told in the inbox and the security page's take-back notice points there. Prototype collaborators exist only on SQLite stores: the prototype workspace tables are never created on PostgreSQL.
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
