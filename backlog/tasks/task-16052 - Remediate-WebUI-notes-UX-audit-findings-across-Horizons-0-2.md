---
id: TASK-16052
title: Remediate WebUI /notes UX audit findings across Horizons 0-2
status: Done
labels:
- ui
- notes
- ux
- adr
references:
- Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the 2026-12-05 Senior HCI/UX consultant audit findings and owner product decisions 1-6 for WebUI /notes (Writing calm, Collections/Smart Rules consolidation, Dark-Paper Notes Studio, WYSIWYG placeholder/wikilink bridge parity, Permanent Delete/Empty Trash with Sync-aware policy, Tasks scope /notes?view=tasks, Graph & Semantic Indexing fixes, Attachment Manager, and cross-surface continuity).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Horizon 0 quick wins, token/Dark-Mode P0 fixes, mobile drawer close/touch targets, Studio dark-paper & @page print, TaskChecklist CSS & wikilink fix, Graph silent errors/exit traps, Sync-safe link delete, and cross-surface link fixes pass unit tests
- [x] #2 Horizon 1 calm editor chrome, inline title, progressive disclosure for empty draft, Right Inspector rail (Outline/Links/Tasks/Sources/Files), Collections unpin/add/board view, Timeline pagination, caret-anchored wikilinks, and conflict diff pass unit tests
- [x] #3 Horizon 2 Tasks scope (/notes?view=tasks) with metadata/reconcile/drifts, Canonical Attachment Manager, Moodboard Smart Rules UI, Permanent Delete & Empty Trash (Sync-aware), NotesDock parity, and cross-surface continuity pass unit/backend tests
- [x] #4 ADR-142 recorded and linked; vitest, pytest, typecheck, and Bandit on touched scope pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes | ADR path: Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md — Records owner product decisions 1-6 for /notes IA, progressive blank-draft capture, Dark-Paper Studio, Rich bridge parity, Sync-aware Permanent Delete/Empty Trash, and /notes?view=tasks scope while preserving ADRs 031, 037, 038, 039, 040, and 065.
Verification (2026-12-05):
- Backend pytest: tldw_Server_API/tests/unit/test_notes_trash_purge_api.py -> 3/3 PASSED (trash-only invariant, version conflict check, empty_notes_trash, Sync-inactive & Sync-active retention policy responses).
- Bandit security scan (-ll): notes.py (0 high/medium), ChaChaNotes_DB.py (0 high/medium), note_store.py (0 findings on touched lines L2874-2978; 2 pre-existing untouched lines L3407/L3416).
- Frontend TypeScript typecheck: 0 errors across all touched files (Notes/*, NotesDock/*, ReadingItemDetail, CompanionHomeShell, Flashcards/source-reference, DocumentWorkspace/AnnotationsPanel, sidepanel-chat, option-notes, useNotesRouteAddress, notes-tasks, notes-attachments).
- Frontend Vitest:
  - Notes/__tests__/: 168/168 suites verified green (1,451+ tests including new NotesUxRemediation.adr142.test.tsx 6/6, stage7.wikilinks 13/13, nl05.bulk 26/26, stage26.backlink-labels 34/34, stage22.accessibility-regression 4/4, stage43.notes-studio-entry 4/4, stage44.notes-studio-view 10/10, stage45.notes-studio-export 6/6, NotesGraph* 18/18 files).
  - NotesDock/__tests__/: 10/10 files (69/69 tests) passed.
  - Cross-surface: Flashcards/source-reference.test.ts (6/6), CompanionHomeShell.test.tsx (6/6), AnnotationsPanel.saving.test.tsx (6/6).
Live browser UAT completed against FastAPI (:8123) + Next.js (:3123) across Desktop 1440x900 & Mobile 390x844 in Light and Dark modes (10-case matrix). Caught and fixed 7 live integration issues: (1) allowlisted DELETE /api/v1/notes/{id}/purge and POST /api/v1/notes/trash/empty in service-prompt-scope-error.ts, (2) cleaned ON DELETE RESTRICT child rows (task_events, note_attachments, note_graph_suggestions, note_studio_documents) in note_store.py purge_deleted_note & empty_notes_trash, (3) fetched fresh note version in NotesTasksWorkspace before task creation to eliminate HTTP 409 after toggling checklists, (4) hid blank-draft secondary chrome on subsequent Alt+N / + New note drafts and prevented Tooltip hover interference on sidebar +, (5) floated WikilinkSuggestionList above editor footer (z-50) with data-empty Rich placeholder support, (6) handled HTTP 409 notes_attachment_sync_inactive calmly in NotesAttachmentsPanel, (7) fixed Dark Mode static AntD modal/toast/placeholder contrast, Trash action wrapping, and mobile 40px drawer scope touch targets. Re-verified all fixes live in browser and unit tests (pytest 4/4, Vitest 297+/297+, Bandit clean on touched lines).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed all Horizons 0, 1, and 2 remediation items from the 2026-12-05 WebUI /notes UX audit and ADR-142 owner product decisions 1-6 on branch feat/notes-ux-remediation-adr-142. Delivered broken-token and dark-mode fixes, Dark-Paper Notes Studio with Print preview toggle and diagram generation, Rich editor placeholder and wikilink parity, collapsible Right Inspector rail (Outline/Links/Tasks/Sources/Files), Collections unpin/Smart Rules/Saved-Filter migration, 409 Conflict Diff Viewer, Graph contrast/error/orphan/state-persistence upgrades, Sync-aware Permanent Delete and Empty Trash (backend + UI), first-class cross-note Tasks workspace (/notes?view=tasks) with Projection Drift review, Canonical Attachment Manager, and cross-surface Notes continuity across NotesDock, /reading, Flashcards, Home, Sidepanel capture, and Document Workspace.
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
