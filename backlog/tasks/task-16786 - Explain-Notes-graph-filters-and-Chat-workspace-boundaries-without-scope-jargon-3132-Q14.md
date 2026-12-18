---
id: TASK-16786
title: Explain Notes graph filters and Chat workspace boundaries without scope jargon
  (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The terminology guard only catches scope as a standalone heading. Name the visible notes, workspace relationship or source count directly, including the English extension catalogs and fallbacks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reject scope in primary labels and preserve support text and placeholders.
- [x] #2 Explain the Notes selector and both Chat history restrictions, and show the source count without jargon.
- [x] #3 Check all English source and extension catalogs and verify the affected controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply the existing UX review section 10.8 terminology rules without changing selection or ownership checks.
The new rule and Server history test failed before the fix. vitest run ServerChatList.reliability.test.tsx ServerChatList.history-ux.test.tsx LocalChatList.on-device.test.tsx NotesGraphToolbar.i18n.test.tsx SharedWorkspaceChatPane.render-cap.test.tsx passed 134 tests. Playwright Chromium verified the real graph group name and keyboard changes using Enter and Space with the English catalog. Node copy lint 22 tests, --all --check-mirrors and origin/dev --check-mirrors passed. Shared lint 7036 files, strict tsc, ratchet 38 files and WebUI typecheck passed. No Python changes for Bandit. Native listening remains unverified.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Name the notes shown in the graph and the sources for shared Chat. Explain the workspace restriction in server results and missing workspace information on device copies. Keep help and placeholders outside the primary copy lint.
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
