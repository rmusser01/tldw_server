---
id: TASK-15768
title: Verify shared snapshot state against the frozen WebUI dependency graph
status: Done
labels:
- webui
- testing
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI test command discovers shared UI test files, but their static Vitest imports can resolve through the sibling package. Valid snapshots then fail to find their initialized state. Reproduce with Flashcards and ContentViewer, and keep the shared package and WebUI commands working with their own setup files. Source finding TASK-15723.238 in PR #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The standard WebUI test command runs shared inline and external snapshots with no obsolete snapshots and writes no snapshots in CI.
- [x] #2 The shared package executes its own snapshot suites unchanged, and a WebUI-owned routing or storage suite remains green under the WebUI configuration.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Use the current WebUI and shared package test commands as controls. Trace module resolution first. Preserve the existing route and browser storage shims, suite inventory, coverage provider and test files. No new architectural rule is proposed.
The original 6fb5d1cb lockfile pinned WebUI jsdom 27.4 independently from shared jsdom 28.1. An existing installation with those peers reproduced three obsolete external snapshots and, with the Notes suite, a missing snapshot state for an inline assertion. Dedupe and a direct test alias did not cure the mismatched installation. Upstream 550fbe27d2 under TASK-13817 already aligned both manifests and the lockfile on jsdom 28.1.0.
An isolated install from dev 99bb66c1ae using bun install --frozen-lockfile --offline --ignore-scripts resolved both packages to the same Vitest 4.0.18 and jsdom 28.1. No resolver patch was applied. The normal WebUI test:run passed all 33 checks for Flashcards external snapshots, ContentViewer external snapshots, Notes inline snapshot and WebUI logout. The normal shared package command passed all 27 shared assertions. Both existing snapshot files, the inline test, the WebUI configuration and bun.lock still matched their committed blob hashes after both CI-mode runs. Bandit has no Python scope for this evidence-only record.
Published with the upstream verification batch at https://github.com/rmusser01/tldw_server/pull/3758. Related current-dependency results also apply to the two ContentViewer snapshots exercised in PR #3772.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The upstream dependency alignment resolves TASK-15723.238 on a clean dev installation. All 33 WebUI and 27 shared assertions passed through the supported commands with no obsolete or modified snapshots. The previous installation retained separate Vitest peer sets after the manifests changed. No further runner change is necessary.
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
