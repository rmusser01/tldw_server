---
id: TASK-16578
title: Explain Chat Workspace send and model recovery errors (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Workspace exposes diagnostic submit strings and raw model and account lookup failures. Prefer the submit recovery message and shared localized guidance while preserving ownership and retry behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Map failed and interrupted sends, retries, scope lookup and model list failures to safe guidance in the composer and published send state. Honor deliberate cancellations.
- [x] #2 Let users reload failed model lists with keyboard focus and retain draft and staged sources. Verify stale responses, account changes and retry paths in tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing chat submission contract and shared localized request helper. Initial regression run had 29 failures. bunx vitest run --maxWorkers=2 MacroRunDetailDrawer MacroStatusCard PlaygroundMessageMacroAddon server-error-message WorkspaceChatPanel chat-macros Message.error-recovery Message.heading-offset PlaygroundUserMessage ChatWorkspaceConsole QuickChatTranscript PlaygroundSelectionSideChat MarkdownPreview Markdown.surfaces Markdown.heading VirtualChatTimeline body.message-memo Message.heading-offset chat-notes-color-classes.guard.test.ts passed 514 tests in 25 files. Playwright Chrome node /private/tmp/work578/browser.cjs with simulated backend responses passed at 320, 375, 768 and 1280 pixels including account change guidance, stale responses, reload, focus, draft and width. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and six script tests, and diff checks passed. Bandit inapplicable to these frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat Workspace now presents recovery guidance for failed sends and interrupted replies while keeping deliberate cancellations quiet. Users can reload a failed or empty model list without losing their draft or staged sources.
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
