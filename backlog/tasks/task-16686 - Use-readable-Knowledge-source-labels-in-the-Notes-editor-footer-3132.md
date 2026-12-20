---
id: TASK-16686
title: Use readable Knowledge source labels in the Notes editor footer (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Notes footer exposes trust and origin identifiers for saved Knowledge answers. Use the same labels as Knowledge and preserve stored source history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render readable trust and evidence origin labels for Knowledge answers and reviewed sources.
- [x] #2 Preserve session identifiers, missing fields and retained metadata through save and reopen.
- [x] #3 Verify the footer in the editor, shared UI gates and narrow browser rendering.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Presentation uses existing Knowledge labels and preserves canonical and portable metadata. Six red regression cases exposed raw identifier text. In apps/packages/ui, bunx vitest run --maxWorkers=2 useNotesEditorState.saved-monitoring NotesManagerPage.stage10.ai-content-assist KnowledgeNoteHistory knowledge-note-provenance chat-notes-color-classes.guard passed 150 tests in 6 files. node scripts/check-chat-notes-copy.mjs --all passed. In apps/tldw-frontend with local webpack on port 18686, TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://127.0.0.1:18686 ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --grep 'Notes explains source history|Notes preview keeps long lines' --timeout=180000 --workers=1 --retries=0 passed 2/2. Verified the full session identifier and readable trust and source labels at 1440, 390 and 320 pixels with synthetic data. node scripts/check-shared-hooks.mjs passed 7024 files with zero failures, scoped tsc and tsc -p tsconfig.strict.json passed, node scripts/check-strict-ts-ratchet.mjs passed 30 files. git diff --check passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Show existing Knowledge trust and source labels for saved answers and reviewed sources. Keep absent fields omitted and wrap long session IDs without changing the stored note.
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
