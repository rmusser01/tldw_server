---
id: TASK-16551
title: Match the MCP CLI Project Researcher preset to deferred LSP capabilities
status: In Progress
labels:
- tests
- mcp
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Check the ordered CLI capability list after 7face0fb2d51 added LSP to the Project Researcher preset. Preserve restrictions on direct use.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check the complete ordered capability list and the distinction between deferred LSP tools and allowed tools.
- [x] #2 Verify the CLI and profile suites and the batch guard integration.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only follow-up to TASK-568 and TASK-15017. ADR assessment — no new decision. This tests existing preset metadata without changing access policy. Reproduced on dev 46e5abacc51 and the combined #5443 and #5590 trial.
Passed all 127 CLI and profile checks on dev 46e5abacc51. Passed 904 checks with the local #5443 and #5590 integration, covering transport, CLI, protocol, package boundaries and profiles.
PR #5871 on 5c79c5e4dd4. The ordered capability list landed separately in 242ccee19cd. Retained all four checks for deferred tooling and absent direct grants. All 131 CLI, preset and task checks passed, as did Ruff, the ID check and Bandit review. This test-only repair needs no additional user documentation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verify the explicit LSP capability in the CLI and ensure the tools remain deferred and absent from direct grants.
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
