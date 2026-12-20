---
id: TASK-16749
title: 'Restore responsive Chat workspace coverage for #3132 keyboard and layout checks'
status: Done
labels:
- frontend
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The responsive workspace fixture lacks the store subscription contract and crashes before the Chat pane, tabs and focus assertions run. Match sibling static fixtures without changing production behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Provide the subscription and teardown contract in the static test fixture.
- [x] #2 Run all responsive Chat workspace tests and inspect any remaining failures.
- [x] #3 Preserve production permissions, focus behavior and layout checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Match the existing static workspace fixtures in the desktop layout, shortcuts and polling suites. The initial responsive run failed 34 of 36 tests because the mocked store has no subscribe method at index.tsx:1377. The test and subscription were unchanged from origin/dev.
From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 ResearchWorkspace.stage2.responsive.test locale-mirror locale-copy cockpit-rail-jargon SharedResearchWorkspace. passed 107 tests across nine files, including 36 responsive tests with their original assertions. node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json and node scripts/check-strict-ts-ratchet.mjs passed from apps/tldw-frontend. git diff --check passed. Three unrelated source folder and reorder tests failed identically against a git archive of origin/dev f77db8f97ae. No production or Python change, UI runtime, docs or Bandit required.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Provide the missing mock subscription and unsubscribe callback so workspace tab, responsive layout and keyboard focus assertions run again.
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
