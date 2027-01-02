---
id: TASK-16698
title: Keep whole characters in Chat and Notes previews and Notes row titles (#3132)
status: Done
labels:
- accessibility
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clipping by code unit or code point can split an emoji, flag or accented letter. Keep full accessible Notes titles, intact cover initials and complete visible characters in bounded shared Markdown previews.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat and Notes previews retain complete characters at text and Markdown scan boundaries, including fenced and multiline cases.
- [x] #2 Active and Trash rows retain full titles for assistive technology. The collection cover fallback shows one complete initial without duplicating the name.
- [x] #3 Verify focused and regression suites, frontend gates and browser rendering.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses Intl.Segmenter in the shared preview helper and existing row CSS. Older runtimes without Segmenter retain the code-point fallback. Scan lookahead is capped at 64 additional UTF-16 units and omits a cluster if still incomplete. Eight failing cases reproduced the original problem. In apps/packages/ui, vitest run plain-text-preview.test.ts NotesListPanel. NotesSidebar. MarkdownPreview.test.tsx note-search-preview NotesDockPanel. chat-notes-color-classes.guard.test.ts --maxWorkers=2 passed 331/331. In apps/tldw-frontend, playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 -g 'whole characters' passed 1/1 with the mock server at 390px. Shared lint, strict tsc, strict ratchet, scoped tsc --noEmit -p /private/tmp/probe698.json and git diff --check passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep complete accented letters and emoji in plain Chat and Notes previews. Let the list truncate titles visually and prevent decorative collection covers from repeating note titles.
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
