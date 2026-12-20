---
id: TASK-16682
title: Check selectable Chat and Notes class maps against the workspace scale (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The guard missed an off-scale heading selected through a local size map. Check statically available class alternatives used in JSX without treating adjacent labels as styles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Follow direct and aliased local map selections while preserving source lines and control context.
- [x] #2 Exclude unrelated keys and respect overrides, mutation and shadowing.
- [x] #3 Verify the guard on both Chat and Notes clients and the design drift suite.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This extends existing static analysis with no runtime or API change. Both new fixtures failed before the fix. In apps/packages/ui, bunx vitest run --maxWorkers=1 chat-notes-color-classes.guard drift-rules drift-report drift-tokens drift-cli passed 210 of 211. The CLI subprocess case exceeded 15000ms twice. bunx vitest run --maxWorkers=1 --testTimeout=60000 drift-cli passed 29/29 including that case in 21693ms. No committed timeout change. node scripts/check-chat-notes-copy.mjs --all passed. In apps/tldw-frontend, node scripts/check-shared-hooks.mjs passed 7018 files with 0 failures, tsc -p tsconfig.strict.json and scoped tsc passed, node scripts/check-strict-ts-ratchet.mjs passed 30 files. git diff --check passed. The broken-image detector exception applies only to inert JSX in drift-rules.test.ts. No rendered UI changed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Inspect local class alternatives at their JSX use site while retaining dynamic diagnostics, control context and source locations. Preserve field selection, shadowing and overrides. Both clients passed.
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
