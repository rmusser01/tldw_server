---
id: TASK-16681
title: Bring shared Chat and Notes empty states onto the workspace scale (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat onboarding and the Notes editor share an uncovered 18px heading. Long translated actions can overflow and Chat references an unmounted mode deck.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Guard shared empty-state headings and suggestion controls with the Chat and Notes scale.
- [x] #2 Wrap long empty-state copy and controls in narrow layouts without changing actions.
- [x] #3 Link the Chat starter disclosure to the correct mounted panel and verify keyboard operation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the shared heading scale, keyboard disclosure and English glossary rules. Initial tests caught the off-scale heading in Chat and Notes, suggestion button radius, missing disclosure target and catalog entries. In apps/packages/ui, bunx vitest run --maxWorkers=2 PlaygroundEmpty playground-locale-mirror.test.ts Playground.compare-hidden.integration NotesGraphWorkspace.view-mode FeatureEmptyState chat-notes-color-classes.guard passed 65 tests. node --test scripts/check-chat-notes-copy.test.mjs passed 15 tests. Full catalog and origin/dev copy lint passed. node scripts/sync-public-locales.js playground.json from apps/extension restored 40 previously missing English messages alongside 15 new ones. Dry run showed no pending writes. Isolated Playwright Chromium rendered PlaygroundEmpty and the shared EmptyState with simulated connection, navigation and feature flags. Both client Tailwind configs passed at 320 and 1280px with 100% and 150% text, long labels, keyboard disclosure and button activation. Four axe scans found no serious or critical issues. Shared hooks, scoped and strict TypeScript, strict ratchet and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use a 20px large heading and shared control corners for empty states. Wrap long actions, link each Chat mode launcher only to its open panel and include starter descriptions in English copy lint.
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
