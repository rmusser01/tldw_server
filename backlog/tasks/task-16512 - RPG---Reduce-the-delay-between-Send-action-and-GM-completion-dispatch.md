---
id: TASK-16512
title: RPG - Reduce the delay between Send action and GM completion dispatch
status: Done
labels:
- rpg
- webui
- performance
dependencies:
- TASK-16510
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In TASK-16510 the four completion requests took 8.952, 6.910, 4.985 and 6.305 seconds but send-to-result took 17.023, 9.919, 7.602 and 13.421 seconds. Profile rules lookup, current chat reads, and acknowledged input writes separately from model work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Separate pre-dispatch request timings under normal polling and concurrent reads with the existing defaults.
- [x] #2 Reduce unnecessary waits without changing evidence, history fences, idempotency or permissions, and compare real send-to-result timings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Measure browser reads and acknowledgement with two accounts. Protect scope, evidence, stale links, retries and fences. No new ADR needed. Preserve proposed ADR-346 and ADR-347. Plan Docs/superpowers/plans/2026-12-16-rpg-gm-dispatch.md.
The traces showed serialized checks and reads. After the change all four browser turns overlapped capability and session validation, then rules lookup and chat history. The three matched actions had median send-to-dispatch of 1.836 s before and 1.061 s after. Synchronized load was 5.241 s then 1.112 s. Request times also varied. The two regression tests failed first. All 238 tests in 12 files passed, plus focused TypeScript, formatting and ESLint checks. Bandit found no Python files in this UI scope. Evidence and plan results in Docs/superpowers/evidence/TASK-16528/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Overlap two independent pairs of reads while preserving input ordering, privacy, check fences and retry behavior.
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
