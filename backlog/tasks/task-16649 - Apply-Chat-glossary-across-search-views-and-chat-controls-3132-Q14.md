---
id: TASK-16649
title: Apply Chat glossary across search, views and chat controls (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use chat consistently for the object in English playground labels and messages. Preserve voice conversation as an activity and keep technical identifiers stable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Align English catalogs, fallback strings and affected UI tests.
- [x] #2 Catch remaining conversation synonyms in Chat strings and verify search and view controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the established Chat glossary. node --test scripts/check-chat-notes-copy.test.mjs 13/13 after red. node scripts/check-chat-notes-copy.mjs --all and origin/dev passed. bunx vitest run --maxWorkers=2 across changed UI suites and related MenuButton, toolbar, draft, queue and settings tests passed 517/519 with two timeouts. bunx vitest run --maxWorkers=1 ConversationTab.input-number.test passed 16/16 on rerun. playwright test e2e/smoke/chat-header-calm.spec.ts --grep 'calm header' --project=chromium --workers=1 --retries=0 passed 4/4 after the TASK-16650 menu fix and warming Home. Shared hooks, strict tsc, strict ratchet and git diff --check passed. No Python changes for Bandit. Large history fixture verification tracked by TASK-16651.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced conversation as the object name in Chat controls, search and messages. Preserved voice activity descriptions and synced English extension strings.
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
