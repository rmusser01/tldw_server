---
id: TASK-16906
title: Copy a wikilink from a Notes list row (#3131 Q8)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let readers copy a note reference without opening the target or changing a draft.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer an inline action and a row keyboard shortcut in active Notes while preserving the single Tab stop.
- [x] #2 Use canonical ID links where possible, handle legacy titles safely and report clipboard success or failure.
- [x] #3 Verify keyboard and pointer operation and preservation of the editor draft in Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing wikilink syntax and clipboard feedback without changing note storage or server behavior.
Two red tests reproduced the missing action and formatter. From apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 --testTimeout=60000 NotesListPanel.ax03.keyboard-roving /Notes/__tests__/wikilinks.test.ts NotesListPanel.target-size NotesListPanel.stage17.large-list NotesListPanel.nl04.rows passed 46 tests in five files. Playwright Chromium /notes with mock config, API and clipboard verified UUID copy, legacy L shortcut, retained focus, refused write feedback and unchanged draft after two startup timeouts. Shared UI lint, strict tsc and ratchet, full frontend typecheck, extension compile, backlog ID check and four format tests passed. No Python edits for Bandit. Legacy title links follow existing name resolution and can be ambiguous for duplicate titles.
PR #5911 shares its original task ID with the earlier Notes Graph expansion PR #5907. Renumbered this task only to preserve both records.
PR #5912 published TASK-16905 during local verification. The UI code is identical to the revision that passed all 106 list and wikilink tests.
PR #5911 merge validation. Separate the link control and its tests from #5893 changes to pinning, row labels and suggestions. Verify keyboard and pointer copy, safe fallback links and feedback, also with #5893 and #5909. ADR-142 governs the Notes workspace. No new ADR required for existing link syntax or clipboard behavior.
Resolved #5893 conflicts in NotesListPanel.tsx and wikilinks.test.ts. Added a regression for unsafe legacy titles. Two cold runs missed the lazy empty state at one second. Using the existing five-second first-run wait for that assertion, all 102 Notes list and wikilink tests passed against dev. Six list-state tests also passed with both sibling PRs. The combined #5893/#5909/#5911 tree passed 57 focused tests. Isolated Chromium with synthetic notes and a mock clipboard verified UUID copy, legacy L shortcut, unsafe titles, refused writes, focus, draft preservation, pinning and Trash on both the standalone and combined list, plus touch on the combined list. ESLint, focused TypeScript, frontend strict TypeScript, locale parity and diff checks passed. Bandit found no issues and no Python in scope. https://github.com/rmusser01/tldw_server/pull/5911
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Copy links from active rows by button or L without opening the note. Prefer stable IDs and offer a legacy title only when it parses as a complete link. Reuse row labels and keep Copy compatible with the pin, density and rendering changes.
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
