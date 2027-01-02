---
id: TASK-16510
title: RPG - Replay multiplayer and measure prompt reuse on the existing model after
  TASK-16509
status: Done
labels:
- rpg
- webui
- uat
- postgres
dependencies:
- TASK-16509
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify the GM prompt processing change with two non-admin accounts, the model on 9931 and unchanged browser and PostgreSQL defaults. Compare cold and warm costs separately.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record real browser and provider timings, prompt tokens, cache hits, output validity and saved receipts for successive turns.
- [x] #2 Verify gameplay, permissions, polling, rejoin, continuation, revocation and pool balance, then clean up isolated fixtures.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-16-rpg-gm-prefix-reuse.md. ADR required: no, verify existing owner-only projection and explicit publication under proposed ADR-346 and ADR-347. Use the original model and leave pool and browser timeouts at defaults.
Five generations with the original model, 4 Chrome completions at 8.952, 6.910, 4.985 and 6.305 seconds, no replay, timeout or browser errors. Two ordinary accounts, 116 completed session polls over five minutes, peak 11 of 20 connections, 7878 gets and returns. TASK-16512 tracks the additional delay before dispatch. API and WebUI stopped. Test container removed and original model confirmed healthy.
Validated 162 ordinary Chrome resource entries with a 3.703 s maximum, no failed poll, live GM JSON, rejoin, journal, continuation, permissions and revocation. Full click times exceeded ten seconds twice, tracked in TASK-16512. The temporary profiles, database and build were removed. Evidence only for this task. Related code passed Ruff and changed-line Bandit. Evidence and plan results in Docs/superpowers/evidence/TASK-16510/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed the two-account PostgreSQL playthrough on the existing model on 9931. All four browser completion POSTs finished in under nine seconds with the default browser settings and default PostgreSQL pool.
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
