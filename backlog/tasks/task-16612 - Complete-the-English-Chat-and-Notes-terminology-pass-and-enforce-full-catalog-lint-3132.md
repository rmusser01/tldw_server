---
id: TASK-16612
title: Complete the English Chat and Notes terminology pass and enforce full catalog
  lint (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Changed-key lint leaves pre-existing jargon on live labels. Align the scoped English catalogs, fallback strings and extension mirrors and check full catalogs as well as diffs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All in-scope English labels pass the terminology rules, with matching fallbacks and mirrors and technical help retained.
- [x] #2 CI tests catch legacy as well as newly introduced drift. Verify affected Chat, Notes and side panel controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing English catalogs and required lint with no persistence or API changes. Full scan first flagged 31 labels. bunx vitest run --maxWorkers=2 PlaygroundRuntimeInspector PlaygroundContextRail CharacterChatSessionsPanel CharacterControlsSheet PageHelpModal.shortcuts ToolsModelToolsRow Playground.horizon0d PlaygroundCompositionPreview Playground.thread-search.integration Playground.search.integration Playground.cockpit-controls Playground.cockpit-maturity Playground.conversation-reset.integration playground-cockpit-summaries playground-composition-preview CurrentChatModelSettings.conversation-prompt MessageViewSelect FolderChatList TemporaryChatBadge NotesManagerPage.stage26 ControlRow RagSearchBar DocumentGeneratorDrawer ServerChatList.history-ux chat-notes-color-classes.guard.test.ts ComposerToolbar.customize McpToolSelector usePlaygroundRawPreview.mcp-tools passed 530 tests in 32 files. Copy lint against origin/dev and all 10 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint and diff checks passed. 37 labels match mirrors and placeholders. Chrome node /private/tmp/work612/browser.cjs passed 10 standard-motion checks from 320 through 1920px across both styles for temporary badge, Roleplay selection, model summary and tools. Reduced motion popup position requires follow-up. Three adjusted E2E files parsed only, no server suite. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use consistent plain English in Chat and Notes controls and enforce the glossary across unchanged labels in CI.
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
