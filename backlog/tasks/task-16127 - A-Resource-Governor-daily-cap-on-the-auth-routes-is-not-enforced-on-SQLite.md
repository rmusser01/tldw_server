---
id: TASK-16127
title: A Resource Governor daily cap on the auth routes is not enforced on SQLite
status: To Do
labels:
- authnz
- resource-governor
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the 2b dry run of TASK-15682 (outcome A, Ruling 10). No shipped policy sets a daily_cap (resource_governor_policies.yaml:60-100). With one on authnz.forgot_password, forgot-password reserves while it holds its request transaction, and the first second-connection write comes at check time: governor.py:566-572 -> check_daily_cap (daily_caps.py:113) -> _get_ledger (:71) -> ResourceDailyLedger.initialize (Resource_Daily_Ledger.py:70), a second pool.transaction() creating the ledger table. _get_ledger swallows the failure (daily_caps.py:59-75), so the cap is silently not enforced (200, no ledger row). Before TASK-15682's Ruling 9 each request waited out the busy timeout twice; now each fails at once with an error line. After 2b only forgot-password and reset-password reserve while holding the request transaction. Test notes for the first criterion: start from the dry-run probe (ledger 2026-12-04-lock-burndown-2-pr2/dry-run-2b/test_dryrun_rg_probe_sqlite.py) in committed form; _daily_ledger is a process-global cache (daily_caps.py:38, :59-63), reset it with monkeypatch.setattr(daily_caps, "_daily_ledger", None) as tests/Resource_Governance/test_tokens_daily_cap.py:35 does; wrap governor.reserve to show the route itself reserved, since the RG middleware is added only when RG is on at import (main.py:2131-2155) and the route skips its own reservation after an ingress charge (auth.py:1185).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A SQLite test with a daily cap on authnz.forgot_password shows the cap is not enforced (no ledger row, the request over the cap answered 200)
- [ ] #2 The daily cap is enforced on SQLite for the auth routes that reserve while holding the request transaction, and that test passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-16075 to avoid collision with open PR #4395.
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
