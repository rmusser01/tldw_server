---
id: TASK-16048
title: 'Horizon 4.8: Full Horizon 4 Verification, Bandit, Schema Lock, and Live Multi-Viewport
  Audit'
status: Done
labels:
- chat
- webui
- backend
- horizon-4
- verification
dependencies:
- TASK-16041
- TASK-16042
- TASK-16043
- TASK-16044
- TASK-16045
- TASK-16046
- TASK-16047
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: no (verification task enforcing ADR-050, ADR-097, ADR-098, ADR-121, and ADR-138). Run all backend pytest suites, Bandit security scan, ChaChaNotes_DB untouched check, full frontend Vitest + Sidepanel regression + semantic token guard, tsc, scoped ESLint, backlog-py normalize check, and live multi-viewport Light/Dark audit reaching 90/90 (100%) parity.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All new and existing backend pytest suites pass with zero ChaChaNotes_DB DDL changes and Bandit 0 issues
- [x] #2 Frontend Vitest, Sidepanel regression, tsc --noEmit, and scoped ESLint pass with zero errors
- [x] #3 Live multi-viewport Light/Dark verification at 1440x900, 1024x768, and 390x844 passes with zero console/page errors
- [x] #4 walkthrough.md and visual_progress_showcase.md updated to 90/90 (100%) parity with fresh evidence
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Live multi-viewport browser audit caught and resolved a duplicate-React resolution bug (@tanstack/react-virtual pulling packages/ui/node_modules/.pnpm/react@18.3.1) by pinning react, react-dom, and @tanstack/react-virtual in apps/tldw-frontend/next.config.mjs.
Restacked PR #4396 onto rebased PR #4395 (origin/dev), updated ADR-139/140 cross-refs and stripped trailing whitespace for pre-commit, and applied+verified all valid PR #4396 review fixes (Sync v2 device fence/verified blobs/transactional consent/cursor/ChaCha versioning/Dexie pull materialization/SyncConflictDrawer mount, Native Fork owner_key/temp-fork guard/child ref remap, Full Graph Backup two-pass lineage/root_id/owner-scoped sidecars/duplicate message graph remap, Citations unverified error handling/own-note fix/pipeline verification/compact link block, Retained Thinking signature integrity + resolved target provider, FNV-1a voice bucketing parity, opaque Buddy token fingerprint, durable Chat Videos SQLite persistence).
UAT on PR #4396 caught Horizon 4.5 initial linked Research button still labelled 'Follow-up Research' when no research context is attached (breaking PlaygroundForm.follow-up-research.test.tsx:962 and mislabeling initial launches); updating label to 'Start Research' when unattached and 'Follow-up Research' when attached.
Fixed Horizon 4.5 unattached linked Research button label ('Launch Research' when unattached vs 'Follow-up Research' when attached); verified PlaygroundForm.follow-up-research.test.tsx (5/5), PlaygroundForm.signals.guard.test.ts (2/2), scoped ESLint 0 errors, tsc --noEmit 0 errors.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Horizon 4.8 verification complete (90/90 - 100% WebUI /chat Console Parity). Backend pytest: 41/41 H4+ratchet passed, 110/110 test_native_fork_projection passed, 54 passed / 51 PG-skipped test_native_fork_commit. Bandit: 0 issues across all 9 new H4 Python files. ChaChaNotes_DB.py untouched (0 diff). Frontend: tsc --noEmit 0 errors (8GB heap), scoped ESLint 0 errors across all 29 touched/new packages/ui source files, 15/15 H4 Vitest files (200/200 tests) + semantic token guard (3/3) + route registry (9/9) + Sidepanel regression (60/60 files, 543/543 tests) all passed. Live multi-viewport Light/Dark audit on 127.0.0.1:3037 passed with 0 console/page errors after fixing duplicate React resolution in apps/tldw-frontend/next.config.mjs across 1440x900 Light/Dark, /chat/agent -> /chat?mode=agent, 1024x768 (616px center stage), and 390x844 mobile. Updated walkthrough.md and visual_progress_showcase.md to 90/90 (100%).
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
