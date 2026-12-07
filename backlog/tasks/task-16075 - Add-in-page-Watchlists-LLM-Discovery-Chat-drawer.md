---
id: TASK-16075
title: Add in-page Watchlists LLM Discovery Chat drawer
status: In Progress
labels:
- watchlists
- ui
- chat
- discovery
dependencies:
- TASK-16073
references:
- Docs/superpowers/specs/2026-12-07-watchlists-discovery-chat-design.md
- Docs/superpowers/plans/2026-12-07-watchlists-discovery-chat.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add a collapsible slide-over LLM Discovery Chat drawer on the Watchlists page that uses existing /api/v1/chat/completions + /api/v1/mcp/tools/* (Watchlists MCP module + optional web_search) to help users discover, verify, and add RSS feeds and monitored sites with deterministic Verified Feed Cards and live Watchlists UI sync.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Add lazy-loaded WatchlistsDiscoveryChatDrawer accessible from Watchlists header, Feeds tab toolbar, Feeds empty state extraActions, and Command Palette using canonical Watchlists terminology
- [ ] #2 Implement client-side multi-round streaming tool loop (useWatchlistsDiscoveryChat) with ToolCallDeltaAccumulator, server tool_results reuse (no double execution), bounded read-only concurrency (max 3), round cap (6), and unconditional delete-tool exclusion
- [ ] #3 Render deterministic VerifiedFeedCard components from watchlists.sources.test results with inline name editing, duplicate detection, 1-click Add, batch Add all verified, and fallback Test URL chips via testWatchlistSourceDraft
- [ ] #4 Support per-watchlist sessionStorage persistence scoped by accountGeneration, target watchlist selector in All Watchlists mode, Open in Chat handoff (kind=discovery), and live React Query invalidation on mutations
- [ ] #5 Add unit and component tests covering prompt scoping, delta accumulation, server-autoexec deduping, degraded modes, focus restoration, and terminology contracts
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. Governing ADRs: ADR-025, ADR-026, ADR-033. Pure frontend drawer + client-side tool-loop composition over existing Chat, MCP, and Watchlists APIs. Spec: Docs/superpowers/specs/2026-12-07-watchlists-discovery-chat-design.md
Spec audited against codebase (added chatName<->rawName normalization map, TldwChat tool-call progress fix, 18-locale sync, JobPreviewResult.feed_title, auto-exec fallback, WatchlistsEmptyState children slot, ModelSelect readiness reuse, discriminated handoff union). Implementation plan written (6 TDD tasks).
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
