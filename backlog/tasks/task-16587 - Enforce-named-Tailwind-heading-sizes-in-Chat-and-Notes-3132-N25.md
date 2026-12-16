---
id: TASK-16587
title: Enforce named Tailwind heading sizes in Chat and Notes (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close the named utility gap in the required type-scale guard and align affected headings with the 16 and 20px steps.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reject Tailwind text-lg and text-2xl through text-9xl including responsive, important and line-height variants. Keep theme tokens, approved sizes and colors valid.
- [x] #2 Align affected headings, verify both client styles and run the required guard, lint and type checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing frontend-required type guard using the agreed workspace scale. The new fixture failed before enforcement, then the guard identified six real headings. bunx vitest run --maxWorkers=2 NotesManagerPage.stage44 NotesManagerPage.nl15 NotesManagerPage.stage45 NotesUxRemediation ComposerStyleSettings settings-layout QuickChatPopout option-quick-chat-popout QuickChatTranscript chat-notes-color-classes.guard.test.ts passed 126 tests in 14 files including 11 guard tests. Playwright Chrome node /private/tmp/work587/browser.cjs verified computed font sizes and horizontal fit at 320, 375, 768, 1024 and 1920px using rendered components with stubbed services and WebUI and extension styles. Feedback tested only in WebUI. Shared UI lint, bunx eslint components/chat/FeedbackModal.tsx, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The required guard catches off-scale named Tailwind heading sizes even with responsive prefixes and line heights. Six Chat, Notes and Settings headings now use the shared 16px and 20px steps.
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
