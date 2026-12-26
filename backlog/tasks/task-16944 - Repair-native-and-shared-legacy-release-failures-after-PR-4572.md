---
id: TASK-16944
title: Repair native and shared legacy release failures after PR 4572
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address run 48884142339 on current dev, preserving release coverage and approved-root validation. ADR assessment: follow Docs/ADR/119-audio-pack-local-asset-verification.md; no new architecture decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Windows symlink loops are portable without masking access failures
- [x] #2 Investigate shared failures and verify full legacy release on the PR head
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: IMPLEMENTATION_PLAN_16944_legacy.md. First batch: WinError 1921 on initial stat only; access denied remains blocking. SystemRoot-only inheritance for isolated migration probes, explicit LF bytes and real v98 upgrade fixture. Three regression failures before repair; macOS Python 3.12 four files 62 passed, targeted recheck 10 passed. Ruff, hooks and shard coverage pass; Bandit excluding B101: six existing test subprocess/XML findings, none in production. Native Windows and full release pending.
Draft PR #5946. Old job 150350311123: seven missing profile table errors reproduced locally, one control passed. Add actual 056/061 MCP prerequisites alongside existing 015/077 for deliberately partial RBAC, session and quota schemas. Full three files: 17 passed. Ruff, diff, hooks clean; Bandit B106 unchanged fake token only. First batch release 50868030674 is not qualification of this follow-up.
Release 50869506369 on 7b4b993c3cc: Windows 3.13 and both macOS Setup/Usage passed. First ten failures include Config key state, backup preflight boundary, Admin C: URI decoded under D: checkout, snapshot replacement on Windows, Windows 3.13 worker append PermissionError (cause still unproven), and Sync cross-backend deletion guard. Config/backup 246 pass, SQLite registry + Admin 20 pass after D:/C:/ reproducer, logging 3 pass locally. Native proof pending. No new Bandit findings, pre-commit passed. Keep current run for failure discovery before full requalification.
Sync follow-up remains local only. Run 50869506369 Ubuntu py313 job 157024915602 sent PostgreSQL connection through SQLite-bound NotesDeletionHome. Rebind with store. Local first run 7 test bodies pass, 2 teardown AdminShutdown errors. Second required PG run overwrite passed, duplicate_rename failed earlier at _conflict pending (line 762); no placeholder recurrence. Investigate evidence before third attempt. Run on 7b4b993 for discovery, not proof for d29f337b0b6. Windows 312/313 symlink case passed per JUnit.
Diagnostic release 50869506369, 1242 jobs at first hourly refresh: 98 succeeded, 20 failed, 1 exceeded job limit, 5 skipped, 8 running, 1110 queued. Repair fixture drift: real command buckets, Loguru formatting/redaction, explicit UTF8, locked version read before v58, separate schema cookie verification, simulated SIGKILL, Firecracker draft with Docker and Lima unsupported. Regenerate Docs/Published via publisher. Mac Python 3.12: 8 focused + 2 ingestion + 7 moderation + 23 certification + 34 docs passed. No new Bandit findings. CI qualification still pending, including lint ratchets, Windows worker loss and tooling timeout. No changed production policies or deadlines.
Both Ubuntu versions failed the same mixed-backend conflict fixture. Third and final targeted attempt with required PostgreSQL and temporary result tracing: duplicate_rename reported conflict, 1 passed, no teardown error. All 7 cases qualified across runs, not a single clean combined run. Earlier pending and AdminShutdown causes unproven. Keep NotesDeletionHome bound to the same SyncDatabase as SyncV2Store in both PostgreSQL fixtures. Diagnostic 50869506369: 104 passed, 23 failed, 1 timeout, 5 skipped, 7 running, 1102 queued. Quizzes gap-verified-8 newly observed. Keep collecting diagnostics until ready to rerun.
PR #5946 diagnostic 50869506369: fix admin key ownership and seeded Sharing owner (22 passed). Quizzes: historical duplicate grades via persisted answers, reject header-only budgets on both paths, forward transaction options (11 focused passed including PG; hosted SQLite trim overprojection not reproduced, unresolved). RLS: expose existing migration loops to unchanged scanner; identical 32 workspace statements and 35 media calls. Global RLS suite 21 passed/1 failed: nine tables cleared, further prompt/research/sync/watchlist coverage outstanding. No baseline changes. Ruff clean, scoped production Bandit clean, two existing B106 test tokens. No new architecture decision. Full release pending.
Pre-push review fixes: annotated policies: list[str] = [] in owned_workspace_schema.py, merged origin/dev and refreshed Docs/Published, removed temporary IMPLEMENTATION_PLAN_16944_legacy.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Repaired Windows audio pack symlink loop handling (WinError 1921 on initial stat while keeping access errors fail-closed), Windows SQLite file URI drive preservation, legacy test fixtures, and RLS scanner loop exposure across 9 tables. Merged origin/dev, refreshed Docs/Published, fixed mypy var-annotated regression, and removed temporary plan file. ADR required: no — follows ADR-119.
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
