---
id: TASK-16028
title: Add supporting-file import and export bundles for Chat Macros
status: To Do
assignee: []
created_date: 2026-09-27 15:16
labels:
- chat-macros
- follow-up
dependencies:
- TASK-13114
references:
- https://github.com/rmusser01/tldw_server/pull/2951
documentation:
- Docs/superpowers/specs/2026-07-03-chat-macros-design.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Expand the current canonical-YAML-only import/export to portable macro bundles with supporting files. Keep unrelated ACP retention and foreground execution outside this task. Design the archive format and security contract before implementation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Approved scope defines supported files, portable bundle format, collision behavior and compatibility with YAML-only import/export.
- [ ] #2 Export/import round trips a macro and its permitted supporting files without executing content during import.
- [ ] #3 Import rejects traversal, unsafe links, disallowed content and size/count violations; invalid or interrupted imports leave existing definitions intact.
- [ ] #4 Backend and UI tests cover round trips, duplicates, malformed bundles and import/export failures; documentation describes compatibility and limits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Deferred follow-up from the completed Chat Macros v1.1 authoring work. Requires scope/design approval before implementation; no runtime changes made during task creation.
2026-12-04: Renumbered this local Chat Macros follow-up from TASK-13380 because dev already uses that ID. Scope and acceptance criteria are preserved.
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
