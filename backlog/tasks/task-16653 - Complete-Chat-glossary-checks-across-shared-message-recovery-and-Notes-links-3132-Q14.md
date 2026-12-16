---
id: TASK-16653
title: Complete Chat glossary checks across shared message recovery and Notes links
  (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use chat for the object in all remaining in-scope English catalogs, including message recovery, Notes links and related settings. Preserve protocol keys and voice activity descriptions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Enforce object terminology across the existing Chat and Notes lint scope.
- [x] #2 Update English strings, mirrors and affected fallbacks and verify user-facing paths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing glossary rule within its original namespace scope. The new regression test and updated scope badge assertion failed before implementation. node --test scripts/check-chat-notes-copy.test.mjs passed 14/14, and node scripts/check-chat-notes-copy.mjs --all and origin/dev passed. 36 new or changed English strings matched extension translations. bunx vitest run --maxWorkers=2 across the modified suites plus message-delete-feedback message-edit-feedback server-error-message native-character-preflight QuickChatHelperModal CurrentChatModelSettings usePlaygroundQueueManagement usePlaygroundSubmit passed 882/882. After adding four settings strings, bunx vitest run --maxWorkers=1 Playground.horizon0d-retire-pro-and-state.test CurrentChatModelSettings passed 87/87. Chromium component harness at 390 and 1280px verified the unresolved backlink, tooltip IDs, resolved title and six edit/delete error cases. Shared hooks, strict tsc, strict ratchet and git diff --check passed. Scoped tsc exhausted the default heap, then passed at 8192 MB. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use chat consistently in shared message recovery, settings, Notes links and side panel copy. Preserve the specific Temporary chat diagnostic and voice activity descriptions.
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
