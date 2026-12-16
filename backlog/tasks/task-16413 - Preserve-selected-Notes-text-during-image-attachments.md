---
id: TASK-16413
title: Preserve selected Notes text during image attachments
status: In Progress
labels:
- notes
- bug
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A rejected image upload on dev after #4670 removes the text selected in Markdown and Rich editors. Insert at the end of the selection and preserve the text through upload completion and navigation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Rejection retains selected text and later edits in Markdown and Rich editors.
- [x] #2 Successful insertion follows the selection and leaving during upload preserves existing content.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both data-loss regressions failed on dev d70232eee0. ADR assessment follows Docs/ADR/031-notes-capability-sync-domains.md and Docs/ADR/038-canonical-notes-attachment-registry-and-blob-lifecycle.md. No new decision is needed for an editor insertion correction.
Five new cases failed on 028c7e2b21 before the fix. All 73 cases passed across the paste, attachment version and image parsing suites afterward. Scoped shared UI ESLint passed against the unchanged repository baseline. No Python files for Bandit. No public contract or setup changes. The tests exercise the shared UI in jsdom, not a native extension upload. Awaiting merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Insert the upload marker after the selected text in Markdown and Rich mode. The fallback path also inserts without deleting the selected range. Tests cover both insertion paths, formatted text, later typing, a successful upload and leaving the editor.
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
