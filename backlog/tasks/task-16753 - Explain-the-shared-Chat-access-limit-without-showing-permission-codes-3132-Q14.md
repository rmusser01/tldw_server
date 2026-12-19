---
id: TASK-16753
title: Explain the shared Chat access limit without showing permission codes (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workspace header exposes server access enums, including view_chat_add and full_edit. Label the owner's access limit separately from live capabilities and explain it on keyboard focus.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Provide localized labels for supported access levels and safe copy for unknown values.
- [x] #2 Preserve the server capability checks and distinguish the owner limit from editing availability.
- [x] #3 Verify keyboard access, narrow fit and parity with the extension catalog.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The Share dialog and recipient capability flags remain authoritative. Change display copy and keyboard help only.
Five failing assertions reproduced the raw label problem before the fix. From apps/packages/ui ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. shared-research-workspace-reducer.test SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test TableBlock.semantics.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test playground-locale-mirror passed 153 tests in 11 files. node /private/tmp/check753.cjs passed six Chromium checks with the real header and source list, a stub controller and chat pane, and each client’s CSS at 280x360, 390x844 and 1024x650. Tab opened the linked description and leaving hid it. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 21 tests. Shared hooks lint, scoped UI tsc, strict tsc, ratchet and diff checks passed. No live account or native speech check. No separate docs needed or Python for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Name the owner’s access limit in plain language, keep the server-authorized actions separate and explain the editing restrictions on hover and keyboard focus. Unknown limits never reveal internal codes.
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
