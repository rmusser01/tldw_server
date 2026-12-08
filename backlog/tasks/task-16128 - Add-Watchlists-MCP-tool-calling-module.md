---
id: TASK-16128
title: Add Watchlists MCP tool-calling module
status: Done
labels:
- watchlists
- mcp
- tool-calling
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Expose Watchlists management (watchlists, sources/feeds, groups, tags, scraped items, and bounded egress-guarded feed test/autodiscovery) through MCP Unified so external MCP clients and internal Chat/Agent tool calling can view, add, edit, soft-delete, restore, and test Watchlists resources.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Extract shared non-HTTP Watchlists source validation and bounded preview helpers into app/core/Watchlists/ with zero REST regressions
- [x] #2 Implement WatchlistsModule in MCP_unified exposing 22 watchlists.* tools with per-user DB isolation, SQLite pool cleanup, and Postgres content-backend support
- [x] #3 Enforce ADR-026 tenant egress policy across both RSS and site preview paths, including fetch_site_top_links and allow_network_preview gating
- [x] #4 Register watchlists in mcp_modules.yaml (after slides), module_surface.py (write tier), and mcp_tool_categories.yaml
- [x] #5 Add unit, integration, and regression tests covering CRUD, bulk create, soft-delete/restore, isolation, egress gating, and Chat ToolExecutor integration
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. Governing ADRs: ADR-020, ADR-026, ADR-033, ADR-116. Adds a standard domain module to MCP_unified following existing module/config patterns without changing durable architectural rules. Spec: Docs/superpowers/specs/2026-12-07-watchlists-mcp-tool-calling-design.md
Implementation plan: Docs/superpowers/plans/2026-12-07-watchlists-mcp-tool-calling.md
Renumbered from TASK-16073 to TASK-16128 after checking origin/dev and open PRs (overall max 16127).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented WatchlistsModule (22 tools across watchlists, sources/feeds, groups, tags, and scraped items) in MCP_unified with extracted HTTP-free source_validation and source_preview helpers, RSS/Atom feed_title parsing, fail-closed tenant egress in fetch_site_top_links, MCP registration/surface/rate-limit categories, and a JSON-RPC request-id fix in ToolExecutor. Verified with 952 Watchlists+MCP regression tests (plus 63 post-fix targeted tests) and Bandit -ll (0 issues).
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
