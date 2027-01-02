---
id: TASK-16669
title: Prefer the recorded reply model across Chat transcript labels (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Focused replies can announce the requested model instead of the resolved one. Stored and timeline transcripts ignore saved generation metadata. Share model precedence without substituting a character or the current selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The main transcript prioritizes saved and explicitly resolved models over generic request metadata.
- [x] #2 Stored and timeline transcript names include the recorded reply model and retain legacy labels and speaker identity.
- [x] #3 Automatic and unknown placeholders are omitted and non-assistant roles stay unchanged.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This reuses recorded generation fields for presentation without changing stored data or routing. Five regressions reproduced before implementation. In apps/packages/ui, bunx vitest run --maxWorkers=2 Message.error-recovery.integration StoredChatTranscript.test TimelineTranscript.test LocalChatList.on-device Message.routing-fallback.integration message-usage.test chat-model-label.test routing-fallback-audit.test body.message-memo passed 310 tests in 9 files. Isolated Playwright Chromium verified the stored transcript region, level-two heading, recorded and routed model names, omitted placeholders and Alt+ArrowDown focus across three turns at 390 and 1280px with stubbed translations, storage and content rendering. Passed node scripts/check-chat-notes-copy.mjs origin/dev, scoped tsc -p /private/tmp/work669/tsconfig.json, frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and git diff --check. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Main, stored and timeline transcripts prioritize saved and resolved reply models while preserving character names and omitting model placeholders.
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
