---
id: TASK-16876
title: Prototype shared save details in Notes and Chat headers (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Chat save badge depends on a native title and Notes exposes version details on hover. Trial one keyboard and touch disclosure that reports the existing acknowledged status without changing how either page saves.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Provide a default-off, shared status disclosure in both headers with a keyboard and touch target, accessible detail text and Escape dismissal.
- [x] #2 Retain the existing inactive layout, outcome announcements and retry behavior. Verify the prototype on narrow and wide screens and document the trial.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing feature flags, Ant Design Popover and supplied page save states. bunx vitest run --maxWorkers=2 ChatHeader NotesSaveStatus NotesEditorHeader NotesManagerPage.canonical-save NotesManagerPage.stage1.editor-reliability NotesManagerPage.stage22.accessibility-regression useFeatureFlags.rollout chat-notes-color-classes.guard.test.ts passed 165 tests after red discovery and stale detail checks. Chrome Playwright rendered the Chat header and Notes status with seeded data and WebUI storage at 320/375/768/1024/1920. Verified details via touch and keyboard, accessible description, Escape, focus, changed state, independent Retry and no overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python changes. Trial instructions in Docs/superpowers/plans/2026-12-16-3132-workspace-list-density.md. No participant sessions yet. Follow-up needed for the existing Notes offline location string.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Trial a common save explanation control in both headers. Default off pending usability results.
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
