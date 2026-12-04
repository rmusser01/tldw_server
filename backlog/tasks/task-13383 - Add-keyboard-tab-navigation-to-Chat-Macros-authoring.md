---
id: TASK-13383
title: Add keyboard tab navigation to Chat Macros authoring
status: To Do
assignee: []
created_date: '2026-09-27 15:20'
labels:
  - chat-macros
  - follow-up
dependencies:
  - TASK-13114
references:
  - 'https://github.com/rmusser01/tldw_server/pull/2951'
documentation:
  - Docs/superpowers/specs/2026-07-03-chat-macros-design.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete keyboard navigation polish in the Chat Macros authoring/settings tab interfaces using the existing UI patterns. Preserve current dirty-draft and asynchronous identity protections.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Tab widgets support the appropriate arrow-key and Home/End navigation, roving focus and selected-panel semantics.
- [ ] #2 Keyboard switching preserves existing unsaved-edit guards and cannot route stale asynchronous results to another macro or profile.
- [ ] #3 Accessible roles, names, focus indication and keyboard regression tests cover macro and output-profile authoring.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Deferred follow-up from the completed Chat Macros v1.1 authoring work. Requires scope/design approval before implementation; no runtime changes made during task creation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
