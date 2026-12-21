# TASK-16944: Legacy release qualification

1. Complete: inspect run 48884142339 and current shard coverage. ADR assessment:
   follow proposed ADR-119 for local assets; no new architecture rule.
2. Complete for first batch: 62 tests passed; 10 asset/read checks passed again.
   Ruff and hooks passed. Bandit: only existing subprocess/XML test findings.
3. In progress: verify full release on the published branch and triage remaining failures.
