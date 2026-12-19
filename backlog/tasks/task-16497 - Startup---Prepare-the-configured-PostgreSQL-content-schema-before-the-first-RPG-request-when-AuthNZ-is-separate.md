---
id: TASK-16497
title: Startup - Prepare the configured PostgreSQL content schema before the first
  RPG request when AuthNZ is separate
status: Done
labels:
- postgres
- rpg
- performance
dependencies:
- TASK-16493
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The live split-database profile installed ChaCha at startup using DatabaseConfig.from_env (AuthNZ DATABASE_URL). The content database still needed a cold install on the first campaigns requests. This consumed 29.58 s despite successful server initialization and led to two client deadlines.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared content backend in PostgreSQL mode, preserve the existing opt-in path and fail closed on startup errors.
- [x] #2 Verify split database targeting and time simultaneous first authenticated campaign reads against a fresh content database under default settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR-020 and ADR-080 already govern the shared backend. No new ADR. Work identified by TASK-16495.
Reproduced with fresh content after Media startup, content setup ran for 28.779 s in the first campaigns request, warm concurrent reads took 1.07 s. Compare the exact configured content pool object at startup with both AuthNZ environment and file settings.
The explicit AuthNZ URL regression previously routed the installer to SQLite. All 28 startup and target tests passed with the shared content backend. In a fresh split PostgreSQL deployment the installer ran before readiness in 20.961 s and both campaign reads succeeded within 7.03 s. No timeout or pool overrides. Ruff and Bandit have no new findings. Evidence and plan results in Docs/superpowers/evidence/TASK-16495/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The mandatory PostgreSQL installer now uses the same content pool as request handlers. The optional SQLite migration path remains unchanged.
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
