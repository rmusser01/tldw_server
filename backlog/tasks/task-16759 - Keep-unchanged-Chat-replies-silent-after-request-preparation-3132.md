---
id: TASK-16759
title: Keep unchanged Chat replies silent after request preparation (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Shared streaming and processing flags can turn on before a new reply exists. Keep an existing answer from being announced again when a request exits before changing that row.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Suppress completion for unchanged saved replies across processing and streaming
- [x] #2 Preserve successful new replies, continuations, variants and non-text replies
- [x] #3 Verify shared announcement behavior and workspace busy state
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Retain the shared reply completion and transcript log contracts, with a check for unchanged visible content.
Vitest run --maxWorkers=2 Message.error-recovery.integration ChatReplyAnnouncer WorkspaceChatPanel Playground.transcript-log.integration body.message-memo ChatPane.virtualization passed 336 tests. WebUI Playwright chat-message-views.spec.ts -g 'only a settled answer|reading earlier turns' passed 2. bun run build:chrome:prod and packaged Playwright sidepanel-chat-reading.spec.ts passed 6 tests. Shared lint, scoped UI TypeScript, frontend strict TypeScript, strict ratchet and diff checks passed. Browser checks inspect live regions, not native audio. No Python or documentation changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Skip completion cues when a request leaves the same answer, images and tool call IDs in place. Keep the Chat logs busy through processing and scope workspace processing to the latest assistant reply.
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
