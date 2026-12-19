---
id: TASK-16739
title: Announce shared workspace chat feedback and hide raw request errors (#3132
  N24 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Route shared chat events through the shell announcer with a standalone fallback. Avoid reading every countdown tick or exposing server diagnostics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce request outcomes once, with a quiet visual countdown and a retry-ready cue.
- [x] #2 Show safe localized history and submission recovery copy while preserving retry semantics.
- [x] #3 Cover both shell and standalone feedback and verify keyboard recovery.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow NotesSaveStatus and ChatReplyAnnouncer using the optional shell announcer, standalone live feedback and existing request receipts.
Four new failures reproduced unsafe errors and missing shell feedback. Editing during the wait also reproduced a missing ready cue. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 SharedResearchWorkspace. shared-research-workspace-reducer.test SharedWorkspaceChatPane.render-cap chat-notes-color-classes.guard.test passed 98 tests. node --test scripts/check-chat-notes-copy.test.mjs passed 20 tests and node scripts/check-chat-notes-copy.mjs HEAD passed. node /private/tmp/check739.cjs checked keyboard Retry, safe error display, shell and standalone feedback in six Chromium cases at 280/360/900px with both clients' generated styles, synthetic data, model stub and callback capture. Shared UI lint, strict tsc, strict ratchet and git diff --cached --check passed. No Python for Bandit, documentation changes, native listening or live server testing.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Send shared chat outcomes through the shell with standalone alerts and status fallback. Hide diagnostics, preserve uncertain request retries and announce the start and end of waits even when the draft changes.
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
