---
id: TASK-18713
title: Consolidate 14-PR TASK-13526 Frontend/UI Architecture Refactor Stack (#5845..#5885)
status: In Progress
labels:
- frontend
- ui
- extension
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 6 high-priority rollup consolidating all 14 stacked TASK-13526 frontend/UI architecture refactor PRs (#5845, #5847, #5849, #5850, #5851, #5855, #5862, #5864, #5865, #5872, #5875, #5876, #5881, #5885) cleanly onto origin/dev, preserving TASK-16954 @tanstack/react-virtual ESM resolution in apps/scripts/vitest-shared.mjs and folding in review fixes from #5845 and #5872. ADR required: yes — updates Docs/ADR/308-frontend-config-service-below-api-client.md and carries Docs/ADR/348-extension-package-ships-only-chrome-message-catalogs.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All 14 TASK-13526 stack PRs and follow-up review commits cleanly consolidated onto origin/dev with TASK-16954 ESM resolution preserved
- [ ] #2 CI contract tests (path_classifier, license_first, frontend_required, docs/backlog ratchets) and Python static gates pass
- [ ] #3 Frontend mechanical gates (check-shared-hooks, strict TS, import ratchet, ESLint) and targeted unit/contract tests pass
- [ ] #4 Pre-push code review passes with all Critical and Important findings resolved
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
