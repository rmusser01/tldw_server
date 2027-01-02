---
id: TASK-18531
title: Stop the MCP metrics collector when the MCP server shuts down
status: Done
labels:
- mcp
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
MCPServer.initialize starts MetricsCollector._collection_loop but nothing stops it, so the task outlives MCPServer.shutdown, also after a failed app startup releases the server. A second initialize on the same server also leaves its maintenance loops off and makes the next shutdown a no-op.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 MCPServer.shutdown stops the collection task that this server started
- [x] #2 Shutdown leaves a collector that another owner started running
- [x] #3 Shutdown after a failed initialize also stops the collection task
- [x] #4 After app shutdown, the next startup in the same process gets a new server whose loops run and stop again
- [x] #5 Initializing a server that was already shut down is refused and starts nothing
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Small lifecycle fix inside existing boundaries.
Shutdown is final because the protocol closes idempotency for good. App shutdown empties the app_services slot and also stops a server that a request started after startup failed.
In-app MCP tree before the last review fixes: 4961 passed; of 67 failures and errors, 60 pass on a rerun without a custom --basetemp and 7 fail the same way on dev afa258708c3.
tests/MCP_unified, Governance, startup and shutdown tests: 1484 passed; the 51 failures and errors came from a custom --basetemp and pass without it.
Final code: 323 passed (contracts, shutdown cleanup, Streaming) and 953 passed (in-app tests that use the MCP server). Static lint suite 117 passed, Bandit clean, mypy and ruff ratchets clean.
Known gap, older than this change: a shutdown that lands during a running initialize still leaves initialized=True on the shut-down server.
USER_GUIDE.md drift is not part of this task: open PR 5689 makes both copies identical.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
MCPServer.shutdown stops the metrics collection task it started and leaves one started elsewhere. A shut-down server refuses to initialize again, and app shutdown drops it so the next startup in the process gets a new one.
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
