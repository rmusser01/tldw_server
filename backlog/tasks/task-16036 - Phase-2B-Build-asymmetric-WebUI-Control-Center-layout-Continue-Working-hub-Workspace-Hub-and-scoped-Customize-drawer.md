---
id: TASK-16036
title: 'Phase 2B: Build asymmetric WebUI Control Center layout, Continue Working hub,
  Workspace Hub, and scoped Customize drawer'
status: Done
labels:
- webui
- ux
- layout
- companion-home
- phase-2
dependencies:
- TASK-16035
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address P1-1, P1-4, P2-3, and WebUI/Sidepanel divergence: break flat layout parity between WebUI and extension sidepanel by mounting WebControlCenterLayout (compact 52px Command Strip, 65%/35% asymmetric 2-column grid at 1024px+, single-row horizontal mobile filter strip keeping Action Center above the fold) on options while keeping a lean capture-first SidepanelHomeLayout on sidepanel. Consolidate ResumeWork/GoalsFocus/ReadingQueue/RecentActivity into a single non-duplicative tabbed Continue Working panel (All/Chats/Reading/Notes/Goals with inline goal check-in), elevate a 2x4 Workspace Hub + System Health card into the right rail, and upgrade CustomizeHomeDrawer to cover all zones with Reset to default and account-scoped storage.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 WebUI renders asymmetric 2-column Control Center at >=1024px with zero orphaned grid voids; mobile shows Action Center above the fold
- [x] #2 Extension sidepanel retains a compact capture-first single-column layout sharing headless hooks and row primitives
- [x] #3 Continue Working consolidates Chats, Reading, Notes, and Goals without duplication and supports inline goal progress updates
- [x] #4 Workspace Hub and System Health appear in the right rail; CustomizeHomeDrawer covers all zones, supports Reset to default, and scopes layout persistence per account
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (governed by Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md).
Governing ADR renumbered to Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md (TASK-16032).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Phase 2B: diverged WebUI Control Center (surface='options') from extension sidepanel stack (surface='sidepanel'), built compact Command Strip (~52px), asymmetric 2-column grid (minmax(0,1fr)_360px), ContinueWorkingPanel (All/Chats/Reading/Notes/Goals + inline goal check-in/completion + scoped Goals Personalization opt-in), WorkspaceHubPanel (2x4 launcher + Quick Ingest + ⌘K), SystemHealthPanel, and account-scoped CustomizeHomeDrawer with Reset to default. Verified 7 Vitest files (33 tests) passing.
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
