---
id: TASK-16905
title: Mark the current Markdown section in the Notes outline (#3131 N20)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep writers oriented in long notes using the existing editor selection and outline offsets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Mark only the last visible heading at or before the Markdown caret, including duplicate names.
- [x] #2 Clear before the first section and on blur, and follow outline jumps without editing text.
- [x] #3 Verify with Notes integration tests and Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Derive an accessible section indicator from existing Markdown offsets and editor selection without changing storage or navigation.
The regression first failed with no current button. From apps/packages/ui, node_modules/.bin/vitest run --testTimeout=60000 --maxWorkers=1 NotesManagerPage.stage40.advanced-editing-navigation passed all 28 tests. Playwright Chromium on /notes with fixture API and configuration verified the intro, arrow keys across repeated headings, an outline jump, focus return, blur and unchanged text. Shared UI lint, strict tsc and ratchet, full WebUI typecheck, extension compile, backlog ID check and four backlog format tests passed. No Python edits for Bandit. Markdown caret tracking only. Preview scroll tracking and rich text are separate work.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Identify the current section by heading offset in Markdown edit and split views. Expose it with aria-current and a visual highlight, then clear the marker when the caret leaves the editor.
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
