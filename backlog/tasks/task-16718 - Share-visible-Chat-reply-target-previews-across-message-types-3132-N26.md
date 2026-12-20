---
id: TASK-16718
title: Share visible Chat reply target previews across message types (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared plain text formatter for both Reply actions so the composer describes the chosen message without markup, hidden assistant reasoning or diagnostic details.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared bounded excerpts for assistant and user replies in both composers
- [x] #2 Keep original target identity and public error text, with a localized fallback for empty previews
- [x] #3 Verify real Reply actions and Unicode boundaries
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the shared plain-text formatter and existing reply target state. No message or persistence contract changes.
Shared UI vitest run --maxWorkers=1 Message.error-recovery.integration.test.tsx PlaygroundUserMessage.design-system.test.tsx Message.memoization.test.tsx plain-text-preview.test.ts reproduced all five new failures and then passed 287 tests. Verified both Reply actions and inspected both composer consumers. Playwright Chrome node /private/tmp/verify718.cjs passed at 320 and 1440px with a fixture store, keyboard activation of the user bubble and direct checks of the assistant formatter, fallback and Unicode. Frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and scoped UI tsc --noEmit -p /private/tmp/probe718.json passed. No Python code for Bandit. No workflow changes needing docs. Native screen-reader listening remains untested.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both Reply actions use a shared bounded plain-text excerpt. Keep the original target identity and localized public error wording, omit assistant reasoning and fall back to Message when no visible text remains.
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
