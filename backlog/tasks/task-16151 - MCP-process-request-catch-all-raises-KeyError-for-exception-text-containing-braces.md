---
id: TASK-16151
title: MCP process_request catch-all raises KeyError for exception text containing
  braces
status: To Do
created_date: 2026-12-10 07:26
labels:
- mcp
- backend
- bug
- follow-up
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
MCPProtocol.process_request's catch-all logs with log.exception(f'...error={masked}', extra=...). Loguru formats the message with the call's kwargs, so a tool exception whose text contains braces raises KeyError out of process_request instead of answering MCP Internal error. Found in TASK-13950.222 PR K (embeddings refusal messages hit it before K mapped them to PermissionError).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A tool exception whose text contains braces yields MCP Internal error and is logged
- [ ] #2 A test runs it through the real process_request
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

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
