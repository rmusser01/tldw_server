---
id: TASK-16723
title: Explain Chat side panel connection banner save failures (#3132 Q14 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make inline API key repair accessible and explain rejected writes without surfacing sensitive data.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Give the input an accessible name and localize repair feedback.
- [x] #2 Announce one safe recovery message per rejected save and prevent repeat submissions.
- [x] #3 Check keyboard retry and announcements in tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing shared recovery copy, live announcer and connection actions.
Vitest run --maxWorkers=1 ConnectionBanner.test.tsx useAntdMessage.test.tsx server-error-message.test.ts passed 56 tests after reproducing duplicate submission and missing focus return. node --test scripts/check-chat-notes-copy.test.mjs passed 18 and node scripts/check-chat-notes-copy.mjs origin/dev passed. Chrome Playwright 360px with simulated connection storage and synthetic key verified cancel focus, reset, repeated Enter, sanitized assertive failure and polite retry success. Screen-reader listening untested. node scripts/check-shared-hooks.mjs passed 7030 files, scoped UI and strict frontend tsc passed, node scripts/check-strict-ts-ratchet.mjs passed 34 files. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give the API key field an accessible name, restore focus on Cancel, guard pending writes and announce localized recovery steps through shared Chat feedback.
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
