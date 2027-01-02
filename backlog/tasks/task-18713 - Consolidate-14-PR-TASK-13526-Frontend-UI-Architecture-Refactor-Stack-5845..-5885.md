---
id: TASK-18713
title: Consolidate 14-PR TASK-13526 Frontend/UI Architecture Refactor Stack (#5845..#5885)
status: Done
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
- [x] #1 All 14 TASK-13526 stack PRs and follow-up review commits cleanly consolidated onto origin/dev with TASK-16954 ESM resolution preserved
- [x] #2 CI contract tests (path_classifier, license_first, frontend_required, docs/backlog ratchets) and Python static gates pass
- [x] #3 Frontend mechanical gates (check-shared-hooks, strict TS, import ratchet, ESLint) and targeted unit/contract tests pass
- [x] #4 Pre-push code review passes with all Critical and Important findings resolved
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Consolidated all 14 stacked TASK-13526 PRs (#5845, #5847, #5849, #5850, #5851, #5855, #5862, #5864, #5865, #5872, #5875, #5876, #5881, #5885) plus #5845/#5872 review fixes onto origin/dev (2be5003d19f). Resolved vitest-shared.mjs vs TASK-16954 conflict via webUiPackageEntrypoints (@tanstack/react-virtual -> dist/esm/index.js). Synced .github/license-first-paths.json, DIRECT_TRIGGER_DIGESTS, Docs/Published/ADR/308, Docs/Published/ADR/348, and ADR READMEs. Pre-push adversarial review (30992a99) fixed 4 Important findings (ADR-308 Published parity, shuffled-order mock leakage in get-html/get-tab-contents dispatch tests, TASK-16954 ESM pin in vitest-configs-contract.test.ts, and invalidateProvidersStatusCache() on disconnectOpenAIOAuth/switchOpenAICredentialSource) + 5 Minor hardening fixes; re-audit signed off Ready to push: Yes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wave 6 consolidated 14 stacked TASK-13526 frontend/UI architecture refactor PRs (#5845..#5885) onto origin/dev. Verified: Python CI contracts 448 passed (path_classifier, license_first_admission, license_first_workflow_contracts, frontend_required_workflow), Python guard/ruff/mypy 0 findings, Bandit N/A (only 2-line path_classifier.py tuple + CI tests touched; frontend TS/MJS changes), check-shared-hooks 7008 files / 0 failures, check-ui-import-cycles 6836 files / 0 failures / 0 boundary violations, strict TS ratchet + tsconfig.strict passed, WebUI ESLint 0 errors, targeted WebUI/packages-ui/extension tests 522+ passed including --sequence.shuffle seeds 42 and 99 (0 failures), and backlog format ratchet 4 passed. ADR required: yes (Docs/ADR/308 and Docs/ADR/348 updated and synced to Docs/Published/ADR/).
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
