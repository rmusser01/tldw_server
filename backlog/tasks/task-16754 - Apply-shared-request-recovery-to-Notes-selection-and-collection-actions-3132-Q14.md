---
id: TASK-16754
title: Apply shared request recovery to Notes selection and collection actions (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four list actions discard errors and show generic copy. Distinguish refused or uncertain writes, scope changes and throttling without surfacing request diagnostics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep the page selection and show specific recovery when selecting all matches fails.
- [x] #2 Use shared request guidance for collection removal, rules and saved filter migration while retaining ownership checks and unsaved edits.
- [x] #3 Verify failure cases and English catalog parity across both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Retain existing Notes authority checks and ADR-040 and ADR-142 collection APIs. Apply the existing collection write and shared error helpers.
Seven regressions failed before implementation, covering selection error classification, collection changes, absent creation IDs and a failed refresh after a confirmed save. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 NotesManagerPage.nl05.bulk useNotesListManagement useNotesMatchingSelection NotesSidebar.collection-view server-error-message passed 160 tests in ten files. From apps/tldw-frontend, TLDW_WEB_URL=http://localhost:18748 TLDW_WEB_CMD='bun run dev:webpack -- -p 18748' ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium -g 'matching selection|Notes load failure' --workers=1 --retries=0 --reporter=line passed three tests using fixture responses, including a 429 during keyboard selection and light and dark recovery. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 21 tests. Shared UI lint, scoped UI TypeScript, strict tsc, strict ratchet, English extension parity and diff checks passed. No live account or speech checks. No Python for Bandit or separate documentation needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared recovery guidance for matching selection and collection requests. Preserve selected rows and pending rule edits on refusal. Report uncertain creation separately from a failed refresh after an accepted change.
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
