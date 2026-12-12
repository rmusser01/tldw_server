---
id: TASK-16192
title: Clear the Notes axe failures and return focus when the Inspector closes
status: Done
labels:
- ui
- notes
- accessibility
references:
- Docs/Design/2026-12-11-notes-ux-review-round2.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finding R2-VIS-01 (P1): live axe found WCAG 2.2 AA failures.
- Dark theme: white text on `#5c8dff` primary fills, 3.13:1. Affects the Inspector tabs, the attachments filter and the Tasks status chips.
- Light theme: the danger default button (the Collection "Delete") at 4.11:1.
- The Collection card "Remove" target is 54×21 px.
- Once R2-TSK-01 made /notes?view=tasks reachable, axe also flagged two unnamed comboboxes in the Tasks create form (WCAG 4.1.2). The Phase 1 scan had been sent back to the list by that bug and never saw them.

Finding R2-VIS-02 (P1): closing the Inspector with its own button dropped focus to `<body>`.

ADR check: semantic tokens only (`primary-foreground`, `danger-text`); no new tokens. Existing testids and aria contracts are unchanged, and accessible names are added.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Primary fills in Notes use text-primary-foreground
- [x] #2 Dangerous default buttons use danger-text on a tint that keeps 4.5:1 at rest and on hover in light theme; dark unchanged in contrast
- [x] #3 Collection card Remove is at least 24 px tall
- [x] #4 Tasks create-form pickers and the row Priority picker have accessible names
- [x] #5 Closing the Inspector from its own button returns focus to the header toggle
- [x] #6 Live axe: no color-contrast, target-size or label violations on the scanned Notes surfaces in either theme
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `NotesInspectorRail.tsx`, `NotesAttachmentsPanel.tsx`, `NotesTasksWorkspace.tsx`: `bg-primary text-white` becomes `bg-primary text-primary-foreground`.
  - Light is unchanged (the token is white).
  - Dark is black on `#5c8dff`, 6.71:1.
- `tailwind-shared.css`, `.ant-btn-default.ant-btn-dangerous`:
  - Text uses `--color-danger-text`.
  - The tint goes 0.12 → 0.08 at rest and 0.18 → 0.12 on hover.
  - Computed in light: ≥4.75:1 on bg, surface and surface-2 at rest, and ≥4.6:1 on hover. Dark: `danger-text` equals `danger`, at ≥5.4:1.
  - This is a global rule, so every dangerous default button gets the AA fix, not only Notes.
- `NotesSidebar.tsx`: `min-h-6` on the collection card Remove button.
- `NotesTasksWorkspace.tsx`: `aria-label` (the existing placeholder strings) on the Target note and Priority selects.
- `NotesEditorPane.tsx` and `NotesEditorHeader.tsx`: `inspectorToggleRef`. The rail's close focuses the toggle.
- Tests:
  - `notes-contrast-tokens.guard.test.ts`: a token guard, since jsdom cannot measure contrast. Red before the change; it listed the three files and the CSS rule.
  - `NotesUxRemediation.adr142.test.tsx`: combobox names. Red before the change.
  - `NotesManagerPage.stage28.note-address.test.tsx`: Inspector close focus. Red before the change.
- Live axe (`ux-audit/notes-round2/specs/03b-surfaces-after.spec.ts`):
  - Before (`out/p03-*.json`):
    - light: collection color-contrast×1 and target-size×1
    - dark: collection color-contrast×2, target-size×1, editor color-contrast×2 and tasks color-contrast×2
    - focus after rail close: BODY
  - After (`out/p03b-*.json`): no violations in either theme, and focus after rail close is `notes-inspector-toggle`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The scanned Notes surfaces are axe-clean in both themes, and the Inspector no longer drops keyboard focus. 22 neighbouring Vitest files passed (162 tests). Typecheck: no new diagnostics. Bandit: no Python touched.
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
