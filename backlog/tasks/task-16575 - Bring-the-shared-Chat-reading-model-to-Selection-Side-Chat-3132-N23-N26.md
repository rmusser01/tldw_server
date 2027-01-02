---
id: TASK-16575
title: Bring the shared Chat reading model to Selection Side-Chat (#3132 N23 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Selection Side-Chat renders flat paragraphs without a navigable transcript. Reuse Quick Chat log navigation and shared compact Markdown while keeping the isolated conversation and original text actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Label and number turns with screen-reader headings, captured models and times. Support Alt+Up and Alt+Down without stealing focus from nested controls or interrupting readers during streaming.
- [x] #2 Render replies with nested Markdown headings and keep copy, save, account resets and request isolation intact. Verify with focused tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extracts existing Quick Chat transcript behavior for reuse in Selection Side-Chat and passes heading nesting through MarkdownPreview. The new regression failed before implementation because there was no named log. bunx vitest run --maxWorkers=2 PlaygroundSelectionSideChat Playground.horizon1e-selection-sidechat QuickChat quick-chat MarkdownPreview Markdown.surfaces Markdown.heading VirtualChatTimeline body.message-memo Message.heading-offset chat-notes-color-classes.guard.test.ts passed 264 tests. One unrelated Character Quick Chat native integration test requires the opt-in live fixture and was skipped. Playwright Chrome node /private/tmp/turn575/browser.cjs passed at 320, 375, 768 and 1280px with the actual component, simulated streaming service and fixture stores. Checked Alt navigation, nested link ownership, accessible names and heading levels, reader scroll retention, original Markdown saved to Notes, account clearing and overflow. No physical screen reader or live backend. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Selection Side-Chat shares the Quick Chat log and turn components. Each item carries its time, speaker and position, and replies retain the model used. Compact Markdown keeps headings below the turn heading and disables remote image loading and artifact actions. Account changes clear draft text with the conversation.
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
