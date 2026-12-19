---
id: TASK-16593
title: Explain Chat and Compare branch outcomes in plain language (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Branch failures can leak internal codes or exception messages and uncertain outcomes can lead to duplicate retries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use localized shared recovery copy for failed and uncertain branches without changing returned results or showing stale notifications.
- [x] #2 Report bulk Compare outcomes once with accurate counts and recovery advice. Verify the branch and comparison paths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing recovery helper, notification wrapper, selection fence and fork result contract. After 11 red checks, bunx vitest run --maxWorkers=2 messageHandlers.branch branch-projection native-fork-client useChatActions.temporary-fork-ownership chat-action-utils useChatActions.dynamic-ui-action useChatActions.service-prompts useMessage.service-prompts server-error-message.test.ts useCompareMode VirtualChatTimeline PlaygroundCompareCluster Playground.horizon0c-layout-a11y Message.heading-offset Playground.transcript-log.integration PlaygroundChat.compare PlaygroundChat.winner-copy PlaygroundChat.normalized-preview PlaygroundChat.diff-preview PlaygroundChat.model-identity compare-response-diff compare-normalized-preview reasoning-final-answer plain-text-preview Markdown.surfaces message-size.test.ts chat-notes-color-classes.guard.test.ts passed 622 tests in 34 files. Playwright Chrome node /private/tmp/work593/browser.cjs passed 10 cases with WebUI and extension styles from 320 to 1920 px, real Compare and Ant notifications, simulated branch outcomes and stubbed message cards. Verified warning and status semantics and all nine English catalog pairs. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep codes and saved copy identifiers in internal results. Announce a plain recovery action for failed or uncertain branches and a single count for bulk splits. Stop the batch when the source chat changes.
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
