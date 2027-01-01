---
id: TASK-15997
title: 'Horizon 1B (H1.2): Build 3-View Conversation Inspector (Context, Usage & Cost,
  Exchange History)'
status: Done
labels:
- webui
- chat
- ux
dependencies:
- TASK-15996
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Build the 3-View Conversation Inspector inside PlaygroundWorkbenchSlot Inspect tab (D01-D03, C07-C08, X01): (1) Context view with inline prompt/assistant controls, unified source inventory, live composition provenance badges, context-window capacity provenance, and canonical persistence status; (2) Usage & Cost view with estimated vs actual token/cost breakdown (Unknown when unpriced, never /bin/zsh.00), message-level drill-in, active model route, all non-default overrides, and MCP controls; (3) Exchange History view with reverse-chronological turn payloads, tool calls, reasoning disclosures, and runtime stop/regenerate controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Inspect tab switches cleanly between Context, Usage & Cost, and Exchange History views with honest provenance and Unknown pricing
- [ ] #2 All Context, Runtime, Model settings, MCP, and Raw Payload controls work directly from the 3-view Inspector without dead modals or teleporting
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented 3-View Conversation Inspector (Context | Usage & Cost | Exchange History) in PlaygroundConversationInspector.tsx, added bounded 25-entry ring buffer to chat-request-debug.ts (respecting WP-22 opt-in lifecycle), wired into Playground.tsx Zone 4 Inspect tab with context capacity provenance and Unknown unpriced cost handling; 6 Vitest suites (24/24 tests) passing.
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
