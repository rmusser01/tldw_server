# TASK-16944: Legacy release qualification

1. Complete: inspect run 48884142339 and current shard coverage. ADR assessment:
   follow proposed ADR-119 for local assets; no new architecture rule.
2. Complete for first batch: 62 tests passed; 10 asset/read checks passed again.
   Ruff and hooks passed. Bandit: only existing subprocess/XML test findings.
3. In progress: verify full release on the published branch and triage remaining failures.
   Run 50869506369: Windows Setup/Usage passed on 3.12 and 3.13, including
   symlink_loop (JUnit 17475770833 and 17471770572). Config and backup probes:
   246 local passes. SQLite identity and Admin: 20 passes. Snapshot and worker:
   3 local passes, Windows worker append PermissionError not reproduced.
   Verify these changes on a subsequent release run after triage.
