---
id: TASK-16029
title: Expand bundled Chat Macro wrapup presets
status: To Do
assignee: []
created_date: 2026-09-27 15:19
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
Add the deferred built-in wrapup presets after confirming the intended user workflows and output requirements. Reuse the existing preset/step/output-profile model rather than creating another runner or settings store.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Requester-approved preset list defines each preset purpose, branch prompts and output expectations.
- [ ] #2 Presets validate with the existing schema/parser and stay within branch, context and token limits.
- [ ] #3 Selecting each preset produces the intended deterministic mocked branch/merge behavior without changing the existing default preset.
- [ ] #4 Tests and documentation cover preset discovery, command selection and missing/invalid preset behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Deferred follow-up from the completed Chat Macros v1.1 authoring work. Requires scope/design approval before implementation; no runtime changes made during task creation.
2026-12-04: Renumbered this local Chat Macros follow-up from TASK-13382 because dev already uses that ID. Scope and acceptance criteria are preserved.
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
