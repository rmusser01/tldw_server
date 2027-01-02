---
id: TASK-16735
title: Announce Research Workspace Chat outcomes and protect request errors (#3132
  N24 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use shared announcement and recovery helpers for workspace chat, preserve undo notices and distinguish link creation from clipboard failure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce rich undo and plain notices once through the shared message wrapper.
- [x] #2 Keep diagnostics out of connection, submit, share and claim feedback and preserve actionable snapshot status.
- [x] #3 Verify permission errors, clipboard failure, retry behavior and shared announcements.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing shared announcement wrapper, recovery classification, and Research Workspace chat. Preserve API and storage contracts.
Red tests reproduced missing Undo speech, direct transport diagnostics, misreported clipboard failure, and late share and claim results after chat switches. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 --hookTimeout=120000 --testTimeout=60000 ResearchWorkspace/__tests__/ChatPane. useAntdMessage.test.tsx server-error-message.test.ts glossary-terms.test.ts passed 216/216 across 11 files. node /private/tmp/verify735.cjs passed with extracted ChatPane controls and handlers, real Ant, English locales, shared announcements and synthetic requests in 360px Chrome. Verified keyboard retry, denied clipboard manual selection, dismissal focus, permission recovery and two announcements without token or diagnostics. Both copy scans, shared UI lint (7033 files), scoped and strict tsc, strict ratchet and git diff --check passed. No Python changes for Bandit or separate docs needed. Native screen reader listening and a live backend were not exercised.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Research Workspace Chat announces plain and rich messages, gives safe recovery for requests, and provides manual copying after a successful share if the clipboard is unavailable. Discard delayed share and claim outcomes when the user changes chats.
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
