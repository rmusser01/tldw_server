---
id: TASK-15893
title: 'Take-back sweep: what it does not reach, and a notice when a take-back does
  not finish'
status: To Do
labels:
- authnz
- security
dependencies:
- TASK-15683
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The take-back sweep (TASK-15683; ADR 104, "The take-back sweep") pauses, cancels and revokes what an intruder may have set up to act later. Its reviews named things it leaves in place, listed in ADR 104 under "Not swept" and "Known limits": share links to single chat conversations, per-user evaluation webhooks, claims-monitoring delivery settings, organisation invites the account created, and the destinations stored in self-monitoring rules. A take-back that sweeps and then gives up, fails or is cancelled writes no notice at all. Prototype collaborators cannot be swept on a PostgreSQL store, because the prototype workspace tables are created only by the SQLite migrations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Share links to single chat conversations made inside the take-back window are revoked by a take-back and counted in its notice, such links of a locked or deactivated owner are refused, and the notice's sentence that they are not revoked is removed
- [ ] #2 Per-user evaluation webhooks and claims-monitoring delivery settings made or changed inside the window are removed or disabled by a take-back and named in its notice, proven by tests on SQLite and PostgreSQL
- [ ] #3 Organisation invites the account created inside the window are deactivated by a take-back; whether a self-monitoring rule can send to its stored webhook or contact is confirmed in the code, recorded in ADR 104, and swept if it can
- [ ] #4 A take-back that swept something and then gave up, failed or was cancelled tells the owner what it did, also when the address was already restored and the next link is a plain unlock
- [ ] #5 The prototype workspace tables exist on a PostgreSQL AuthNZ store, or the prototype routes refuse there and the documentation says so
- [ ] #6 ADR 104 "Not swept" and "Known limits" are updated to match
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-11-30 with the TASK-15683 pull request. Conversation share links are kept in each conversation's settings in the per-user chat database and all their code is private to api/v1/endpoints/chat.py (_load_knowledge_qa_share_links, _persist_knowledge_qa_share_links), so the sweep needs a core helper first.
Left open by the reviews of TASK-15683, none blocking: (1) the three AuthNZ kinds revoke row by row, so several thousand rows of one kind do not fit in the 20 seconds a kind gets and nothing resumes; one UPDATE per table would. (2) A concurrent writer can set a scheduled task back to configured after the sweep paused it (update_definition rewrites the row with no version check) and the notice still names it as paused. (3) A meetings dispatch that another process delivered between the sweep's read and its write is marked failed. (4) An item paused by the statement in flight when a kind's deadline passes is not listed. (5) The audit write after the unlock has no deadline. (6) The run-cancel loop's offset over-advances when a run leaves the active statuses by another hand (above 100 active runs). (7) Offset paging of workflow schedules has no tie-breaker. (8) The pause of a scheduled task and its audit event are two transactions. (9) WorkflowsSchedulerDB leaks a pool when its constructor raises on PostgreSQL. (10) Two take-backs that finish in the same second share one notice key. (11) The missing-table handling is two four-line handlers in two repositories. (12) Tests not written: the refusal over HTTP on GET /sharing/public/{token}, /verify, /import and POST /prototype-promotions (covered at service level), the notice-write deadline, the warning for a take-back that wrote no notice; the hang test shortens all nine kinds to 0.5 s.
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
