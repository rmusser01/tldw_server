---
id: TASK-16492
title: RPG - Verify live multiplayer using the existing llama.cpp model on port 9931
status: Done
labels:
- rpg
- uat
- postgres
references:
- Docs/superpowers/evidence/TASK-16492/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Repeat the two-account live game with the model already running at http://0.0.0.0:9931. Keep the default 10-second browser deadline and default PostgreSQL content pool, and record actual inference and gameplay outcomes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the active model and prove that the linked AI GM uses the existing endpoint with no substituted model.
- [x] #2 Verify two-account gameplay, consecutive writes, privacy, reconnection and pool behavior. Record delays and any limits observed.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification only, extending TASK-16487. No new ADR required. Preserve ADR-020 and ADR-080.
Two linked turns used the existing llama.cpp model on port 9931. Both browsers kept 10 seconds, PostgreSQL peaked at 11 of 20 and 40 concurrent reads passed. The UI turn timed out and was retrieved as an idempotent replay with no duplicate inference. TASK-16493 covers the cold schema timeout and TASK-16494 covers the slow GM turn. Two short resource entries had no browser status. Reconnect, privacy, continuation and revocation passed. Backlog and evidence only, so Bandit and code test suites do not apply. See linked report for live checks and ADR assessment.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified RVN-Q8_0-multilingual-mtp.gguf through two linked turns, retrieved the saved answer via Retry turn and confirmed one copy in the rejoined player view. Left the existing endpoint unchanged.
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
