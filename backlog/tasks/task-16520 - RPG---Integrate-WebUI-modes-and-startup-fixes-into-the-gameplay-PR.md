---
id: TASK-16520
title: RPG - Integrate WebUI modes and startup fixes into the gameplay PR
status: In Progress
labels:
- rpg
- webui
- startup
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve this thread’s workspace, gameplay verification and startup improvements alongside the main gameplay work, resolving conflicting IDs and code without disturbing the active worktree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Combine both histories with unique task IDs, correct evidence links and passing targeted checks.
- [ ] #2 Verify that the main RPG pull request against dev contains the integration commit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Integration plan in Docs/superpowers/plans/2026-12-16-rpg-webui-pr-integration.md. Reuse the current ADR decisions for gameplay and server startup. No new durable architecture rule.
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
