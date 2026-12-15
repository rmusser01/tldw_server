---
id: TASK-16030
title: Design and implement foreground Chat Macro execution
status: To Do
assignee: []
created_date: 2026-09-27 15:17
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
Deliver the deferred foreground/synchronous execution option for Chat Macros without breaking current background Jobs, cancellation, bounded context or idempotent post-back. Resolve execution/streaming and durable-state semantics through an approved design first.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Approved design defines foreground response/streaming, timeout, cancellation and reconnection behavior and its relationship to Jobs-backed execution.
- [ ] #2 Foreground mode is explicitly requested and honors the same validation, ownership, resource caps and output profiles as background mode.
- [ ] #3 Completion, disconnect, retries and partial failure do not duplicate final messages or lose accurate run status.
- [ ] #4 Existing background behavior remains compatible and regression tests cover both execution modes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment during design must address ADR-003 and any proposed change to user-visible worker ownership; no execution-policy change is preapproved.

2026-09-27: Requester approved a manual task-record renumbering exception because Backlog MCP/CLI do not support changing IDs. The unpublished TASK-13381 collided with a concurrent dev task; proposed TASK-13385 was already claimed by the VN worktree. Renumbered only this new record to the verified-free TASK-13386. No application code changed.
2026-12-04: Renumbered this local Chat Macros follow-up from TASK-13386 because dev already uses that ID. Scope and acceptance criteria are preserved.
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
