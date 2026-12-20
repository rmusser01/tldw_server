---
id: TASK-16927
title: Restore MCP prerequisites in the version 98 usage index fixture
status: Done
labels:
- tests
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The legacy LLM usage index test constructs a version 98 schema without the MCP policy tables. The upgrade stops at migration 113 before the index assertion, both on dev and on #5089.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep the fresh database and pre-99 index checks intact while supplying the earlier MCP and sharing tables.
- [x] #2 Verify the upgrade reaches the latest migration and preserves the user_id, ts index on dev and with #5089.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only. Reuse the fixture from release commit d6cf4ebf6f3 without changing production schema or migration behavior. ADR assessment: no new decision. Existing AuthNZ migration order is unchanged.
Reproduced the missing mcp_permission_profiles error at migration 113 on dev and on #5089. Tested both fresh and historical SQLite fixtures. Using the full migration catalog up to 98, removing the later user_id, ts index, and upgrading through 99 restored the composite index. Two runs to latest retained it and the MCP revision columns. 16 tests passed on dev and all 24 passed with #5089 and #5921, including PostgreSQL rollups. Ruff checks passed. Bandit reported test assertions only. No change to public behavior or documentation.
Renumbered with backlog-py for #5922 because queued #5923 also claimed the original ID. The test files are unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Build the missing MCP prerequisites with migrations 56 and 61 before the existing sharing setup. Keep the historical schema at version 98 and preserve both index assertions. Reuse the release branch helper from d6cf4ebf6f3.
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
