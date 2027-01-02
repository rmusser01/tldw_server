---
id: TASK-16736
title: Enforce Chat typography and control sizes in Research Workspace (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Include the Research Workspace Chat pane in the shared design-system guard and keep header actions, claims, and composer readable at narrow widths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check the whole ChatPane directory for type, control and theme violations across both builds.
- [x] #2 Use shared typography and consistent controls without shrinking touch targets.
- [x] #3 Verify narrow headers, claim wrapping and composer behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend existing Chat and Notes CI coverage and use current type, control and color tokens in Research Workspace. No new theme or component contract.
Red guard reported 29 type/control violations and 19 missing color usages per build. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 --hookTimeout=120000 --testTimeout=60000 ResearchWorkspace/__tests__/ChatPane. chat-notes-color-classes.guard.test.ts recorded 184 passing tests across eight files before interruption. ./node_modules/.bin/vitest run ChatPane.input-availability.guard.test.ts passed the remaining test. node /private/tmp/verify736.cjs used a temporary Chromium fixture with real header, claim markup and composer, synthetic data and generated Tailwind styles from both clients. Six cases passed at 280px touch and 360/900 desktop in both styles, including a 400-character claim, no overflow, strict mode, Send and Stop, 40px desktop and 44px touch composer actions and danger color. Shared UI lint, strict tsc, strict ratchet, scoped UI tsc and git diff --check passed. No Python touched for Bandit or separate docs needed. No native listening or full live application check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Include the Research Workspace Chat pane in Chat and Notes scale and color checks. Wrap header actions and long claims, preserve touch targets, and use defined warning and danger colors.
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
