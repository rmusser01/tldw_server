---
id: TASK-16009
title: 'Horizon 3.0: Draft ADR-121, H3 Spec, and fix workspace instructions/RLS/ADR-050
  close-fence'
status: Done
labels:
- chat
- webui
- acp
- workspaces
- horizon-3
- adr
dependencies:
- TASK-16008
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Draft and index ADR-121 (above origin/dev ADR-120), write consolidated Horizon 3 design spec, fix real-DB backend/absolute_root mismatch in GET /api/v1/workspaces/{id}/instructions, add missing PG FORCE RLS policies for workspace_project_roots/operations/runtime_bindings/file_inventory tables, and enforce ADR-050 native_chat_admission_closed fence on ACP session creation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-121 drafted, accepted, and indexed in Docs/ADR/README.md
- [x] #2 Horizon 3 spec published in Docs/Design/
- [x] #3 GET /api/v1/workspaces/{id}/instructions reads real backend/absolute_root rows and passes real-DB integration test
- [x] #4 PG FORCE RLS covers all 5 workspace_* tables and ACP /sessions/new rejects closing workspaces with 409 workspace_closing
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Rebase onto origin/dev: renumbered Horizon 3 ADR from colliding ADR-121 to ADR-140 (Docs/ADR/140-chat-horizon-3-acp-d5-transport-execution-host-and-agent-workbench.md) and verified all PR #4395 review fixes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Drafted and indexed ADR-121 and Horizon 3 spec; fixed real-DB backend/absolute_root lookup in workspaces.py instructions; added explicit PG FORCE RLS policies for all 5 workspace_* tables in pg_rls_policies.py; enforced ADR-050 native_chat_admission_closed 409 workspace_closing fence on POST /api/v1/acp/sessions/new. Verified 34/34 pytest and 0 Bandit issues.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
