---
id: TASK-16707
title: Use message and reply language in Chat limits, status and recovery (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat Compare, save recovery, voice notices and run controls still describe internal turns. Name the message, reply or action and extend English copy lint to catch these patterns while preserving verbs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 English Chat labels and fallback text use the appropriate user-facing terms and Compare uses the correct catalog key.
- [x] #2 Reject turn jargon in primary labels without flagging turn on, turn off, help or details.
- [x] #3 Check catalogs, UI behavior, lint and TypeScript.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply the existing glossary and copy guard to the current Chat UI and extension locale mirrors.
The new copy guard and Compare translator tests failed before the fixes. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 17 tests, including full English catalogs. Copy lint against origin/dev passed. All 24 changed source keys matched their English extension mirrors and 4 existing aggregate entries matched. cd apps/packages/ui && ./node_modules/.bin/vitest run --maxWorkers=2 CompareToggle PlaygroundCompareCluster PlaygroundRuntimeInspector.first-slice Playground.cockpit-controls Playground.horizon0d-retire-pro-and-state PlaygroundForm.voice-visibility AgentWorkbenchZone4.horizon3 ChatSettings.test.tsx GenerationSection.helper server-error-message.test usePersistenceMode.test CommandPalette. ModelPlaygroundChat.draft-ownership RagSearchBar chat-notes-color-classes.guard.test.ts passed 362 tests in 21 files. Chromium at 390 and 1440 px verified the rendered Compare limit with two models, save and voice warnings, file changes empty state and simulated undo conflict using the compiled components and English catalogs. Shared hooks lint, strict TS, ratchet, scoped TS and diff checks passed. Translation scope is English only. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use message, reply and file-edit language in Compare, voice warnings, save recovery and controls. Correct the Compare translation key and guard the catalog against internal turn terminology.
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
