---
id: TASK-16574
title: Explain Notes offline sync failures and partial results (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Queued saves store raw server messages but show a generic reconnect promise, even when access or validation failed. Use shared recovery copy and distinguish mixed sync outcomes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show translated, actionable recovery for failed queued saves without displaying or persisting raw runtime errors. Keep retry and conflict handling intact.
- [x] #2 Report partial sync without a misleading success toast, verify persistence, account isolation and accessible feedback.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing request recovery translations, editor queue storage and notification patterns without changing transport or retry policy. Seven original regression cases failed before the change. bunx vitest run --maxWorkers=2 NotesManagerPage.stage41 NotesManagerPage.stage47 NotesManagerPage.canonical-save NotesManagerPage.save-state-machine useNotesEditorState notes-save-machine notes-manager-utils NotesSaveStatus server-error-message chat-notes-color-classes.guard.test.ts passed 623 tests across 22 files. Playwright Chrome node /private/tmp/err574/browser.cjs passed 35 checks from 320 to 1920px for retained content, accessible status, safe storage and layout. Used the real editor hook and status markup with simulated server responses, no live backend. Web and extension English keys match. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Queued Notes saves now keep only recognized recovery keys and explain how to recover in a status region. Older error text is removed when drafts load. Mixed sync results report the number synced while preserving unsynced drafts and retry identities.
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
