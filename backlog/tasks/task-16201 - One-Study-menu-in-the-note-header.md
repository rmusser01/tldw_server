---
id: TASK-16201
title: One Study menu in the note header
status: Done
labels:
- ui
- notes
- ux
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
R2-TSK-06 (P3). Study entry points are spread over two places: the header has "Create study pack", and the ⋯ menu has Notes Studio, Generate flashcards and Generate quiz.

Owner decision 6, approved 2026-12-11: one "Study ▾" menu (Studio, Flashcards, Quiz, Study pack). The narrower button is also part of R2-WRI-02's header fit at 1024 px (TASK-16196).

ADR check: ADR-142 header. Keep `notes-create-study-pack-button` (now the menu trigger) and the existing menu keys. Mobile keeps the study items in ⋯.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Desktop header has one Study menu with Notes Studio, Generate flashcards, Generate quiz and Create study pack
- [x] #2 The ⋯ menu no longer repeats them on desktop; Chat about this note stays there
- [x] #3 Mobile keeps the study items in ⋯
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesEditorHeader.tsx`:
  - `studyMenuItems` (Notes Studio, Generate flashcards, Generate quiz, Create study pack) feed a desktop "Study ▾" dropdown (`notes-study-menu-button`). It replaces the "Create study pack" button and `notes-create-study-pack-button`.
  - On mobile the same items stay in ⋯. On desktop, ⋯'s AI group keeps only "Chat about this note", and the group is dropped when empty.
  - A disabled "Create study pack" keeps its name and shows "Save and title first" (antd `extra`), replacing the old tooltip.
  - Menu keys and `handleOverflowMenuClick` are reused.
- Not done, and left out on purpose: print CSS for browser Ctrl+P (the finding's second half). The note's own Print / Save as PDF already prints a clean document; hiding app chrome under `@media print` would touch the global layout outside this slice.
- Tests:
  - NotesEditorHeader stage2: new R2-TSK-06 test (desktop Study menu, nothing repeated in ⋯, mobile keeps ⋯). Red first. NE-08 now checks the Study button.
  - stage43 (×4) and stage3 (×2) open Studio and Flashcards from the Study menu.
  - stage1 checks the disabled menu item and its reason; stage3 checks the enabled item. stage23 uses the new id.
  - e2e: the `NotesPage.studyMenuButton` getter is new. `openNotesStudio` uses it, and so does the notes-flashcards journey.
- Checks:
  - 6 affected files green (stage1, 3, 23, 43, 45, header stage2).
  - e2e `notes-studio-derived-note`: 2 passed.
  - The `notes-flashcards` journey needs a live LLM provider and was not run; only its locator changed.
  - Typecheck: no new diagnostics.
- Live (`out/p10-*.json`, 1440, both themes): the DOM lists the Study menu's four items, and ⋯ is Duplicate, From Template, Pin, Chat about this note, Copy note content, Export, Delete. The screenshot was taken before the popup finished opening.
- Side effect: at 1440 the header now fits on one row and the editor is 475 px (52.8%, was 459).
Integrated dev 32feec3251 into #4728 after #4444 removed the Dropdown import. Both Study Pack handoff tests reproduced the desktop Notes render crash on that integration. The desktop Study button now uses the same MenuButton as More actions. Verified first-item focus, Escape, accessible state, mobile overflow and Study handoff. Passed 124 focused tests and all 504 tests in 47 affected UI suites. ESLint, Ruff, Bandit, Python compilation and API drift checks passed. Frontend type checking passed with the shared dependency link pointed at this branch’s generated API types through a temporary path map. Existing ADR-142 and the shared menu pattern still apply.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All study actions now sit in one Study menu on desktop, and the narrower button helps the header fit. Bandit: no Python touched. Browser Ctrl+P print CSS is left out (see notes).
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
