---
id: TASK-13384
title: Extend Chat Macros authoring failure-path regression coverage
status: To Do
assignee: []
created_date: '2026-09-27 15:22'
labels:
  - chat-macros
  - follow-up
dependencies:
  - TASK-13114
references:
  - 'https://github.com/rmusser01/tldw_server/pull/2951'
documentation:
  - Docs/superpowers/specs/2026-07-03-chat-macros-design.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit the v1.1 macro and output-profile authoring suites and add missing failure-path tests rather than duplicating coverage already added for Qodo findings. Cover asynchronous errors and draft preservation with deterministic service mocks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Coverage audit records which failure scenarios are already tested and identifies concrete gaps before adding tests.
- [ ] #2 New tests exercise uncovered load/validate/save/import/export failures, stale responses and retry behavior while preserving the correct draft.
- [ ] #3 Tests assert observable user behavior and fail against a representative regression; necessary fixes remain scoped to the evidenced gap.
- [ ] #4 Focused tests, lint and applicable touched-scope security checks pass, with remaining gaps documented.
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
