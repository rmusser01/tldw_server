---
id: TASK-16018
title: 'GitHub #3132: Navigate the side-panel Chat transcript with the keyboard'
status: Done
labels:
- github
- accessibility
- chat
- frontend
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/3994
- https://github.com/rmusser01/tldw_server/pull/4332
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the extension side-panel portion of N23 in https://github.com/rmusser01/tldw_server/issues/3132. Match the full-page Chat transcript shortcut described in PR #3994 and keep keyboard reading usable through the side-panel virtual window.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Alt+Up and Alt+Down move focus through side-panel Chat messages when the reader is focused on the transcript or a message. Message editors and actions keep their keyboard behavior.
- [x] #2 The next virtualized row mounts and receives focus if it still belongs to the original chat and the reader is still using the transcript. Moving elsewhere or switching chats retires a pending focus request.
- [x] #3 Keyboard navigation pauses the existing follow-latest behavior. The transcript exposes the shortcuts and remains a single live log.
- [x] #4 Keyboard navigation focuses a default user-message bubble as an article, with the same localized role and message position as other Chat turns.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/049-chat-history-selection-ownership.md governs existing owner-bound selection. This change navigates the displayed rows using the existing virtualizer, scroll behavior and chat source fence. Plan: IMPLEMENTATION_PLAN_issue_3132_sidepanel_transcript_keyboard.md.
Based on origin/dev 9eb144821c. The shortcut only handles the focused log or a message. It uses the current viewport virtualizer, pauses follow-latest through useSmartScroll, and checks both ownership and focus before applying a delayed request. Four regression cases failed before implementation. All 390 tests passed in 16 related suites. A 360px Chromium fixture used the production SidePanelBody and SmartScroll with the real TanStack virtualizer to reach the first and last messages from outside the visible window, navigate adjacent messages, and verify that the composer retains its focus. Shared UI lint and import-cycle checks passed. Scoped ESLint reports only baseline warnings, and TypeScript matched the 12 existing diagnostics. No Python files changed.
Draft PR #4332. Trial merges passed against the current reading model, shared menu, live announcer, request recovery, and side-panel History copy branches.
The default bubble currently renders a div without a name. Follow-up: reuse the outer message renderer’s prepared accessibility label and let the side-panel window recognize semantic and native articles. ADR required: no; the transcript ownership and controls are unchanged.
The default user-message bubble exposes the shared localized Chat message role and ordinal. It supports focused reading with the existing article semantics and stays outside sequential Tab navigation. The real side-panel renderer test reproduced the unnamed wrapper before the fix. All 624 related tests passed across 21 suites, and 159 exact cases reran on the final files. Chromium at 360 px used the production user bubble and virtualizer; the focused accessibility tree exposed User message 1 of 120. Required shared UI lint and import cycles passed, and TypeScript exactly matched the 12 existing diagnostics. No Python or locale files changed.
Resolved the conflict with dev at 5dc32728de by passing the existing localized article name alongside the current user-message variant and rewind controls. The rewind test fixture supplies the same required article name. All 248 focused tests passed across 8 suites, including the side-panel keyboard and fallback tests, shared message and edit recovery, and user-variant rewind. Scoped ESLint and git diff --check passed. The shared UI typecheck reproduced the same 32 diagnostics as dev. No Python files changed in the PR.
Confirmed PR #4332 merged into dev at 8496e829d43. From apps/packages/ui, ./node_modules/.bin/vitest run Message.error-recovery.integration PlaygroundUserMessage.design-system Playground.horizon1d-tree-rewind body.message-memo passed 216 tests as part of the 485-test #3132 rerun. The packaged extension Playwright suite tests/e2e/sidepanel-chat-reading.spec.ts passed six keyboard and announcement checks in TASK-16750. Docs/Development/Chat_Screen_Reader_Smoke.md describes the remaining manual listening checks. No native speech verification claimed. No Python touched for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use Alt+Up and Alt+Down to read the side-panel transcript without losing the focused message when scrolling through virtualized history. User and assistant messages expose their role and position.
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
