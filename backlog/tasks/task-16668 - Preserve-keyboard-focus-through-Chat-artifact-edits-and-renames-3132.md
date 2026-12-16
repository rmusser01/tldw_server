---
id: TASK-16668
title: Preserve keyboard focus through Chat artifact edits and renames (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keyboard activation removes the focused artifact control. Route focus into the editor and back to its trigger when the user saves or cancels, preserving IME input.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Source edit focuses the textarea and explicit save or cancel returns to Edit.
- [x] #2 Rename focuses its field, leaves IME confirmation and cancellation alone, then returns focus to Rename on commit or cancellation.
- [x] #3 Passive panel, document and revision changes do not move focus away from other controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Local refs preserve focus only for explicit actions and the existing composer guard protects IME input. Chromium showed focus loss after Edit and Save, and four regression cases failed before implementation. bunx vitest run --maxWorkers=2 CanvasRevisionsAndAnnotations ArtifactsPanel Markdown.surfaces TableBlock.semantics useComposerCombobox chat-notes-color-classes.guard.test passed 85 tests in 8 files. Isolated Chromium with the artifact panel and live store at 390 and 1280px verified Enter, Space, Escape, simulated IME composition, save, cancel, rename and switching revisions. Scoped TS, shared UI lint, strict TS, strict ratchet, copy lint and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Move focus into the source and title fields on request, restore the trigger on save or cancel, and preserve the revision selector when navigation closes an editor.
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
