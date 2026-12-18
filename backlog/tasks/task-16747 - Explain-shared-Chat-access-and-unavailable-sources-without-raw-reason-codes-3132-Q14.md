---
id: TASK-16747
title: Explain shared Chat access and unavailable sources without raw reason codes
  (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use localized guidance for denied actions and source readiness while retaining server permission checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Replace raw permission reasons with localized guidance and a safe fallback.
- [x] #2 Keep unavailable source diagnostics private and avoid duplicate model prompts.
- [x] #3 Verify denied controls, model recovery and narrow layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use existing playground locale and server capability flags for display-only guidance.
Three failing tests reproduced raw diagnostics. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. shared-research-workspace-reducer.test SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test TableBlock.semantics.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 148 tests in ten files. node /private/tmp/check747.cjs verified disabled search, localized restrictions, hidden source diagnostics and horizontal fit at 280x360, 390x844 and 1024x650 in Chromium using both client styles, real header and sources with stubbed controller and chat pane. Shared UI lint, copy lint, scoped UI tsc, strict tsc, strict ratchet and git diff --check passed. No live server or native reader test. No Python for Bandit or separate docs required.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain known restrictions with localized guidance, hide unknown reason codes and avoid repeating the model setup prompt in the composer. Server permissions still govern every control.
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
