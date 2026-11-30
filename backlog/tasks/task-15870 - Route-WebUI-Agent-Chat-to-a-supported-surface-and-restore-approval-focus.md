---
id: TASK-15870
title: Route WebUI Agent Chat to a supported surface and restore approval focus
status: In Progress
labels:
- webui
- agent
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the shared Agent surface follow-ups TASK-15723.115 and TASK-15723.544 from inventory PR #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The WebUI Agent Chat entry and direct route lead to the supported destination while the native extension can select a workspace and send.
- [x] #2 Resolving a focused approval transfers keyboard focus predictably without redirecting pointer or unrelated focus.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: trace platform routes and live approval ownership, reproduce both failures, correct the platform destination and focus lifecycle, and verify WebUI, native adapter and keyboard paths. ADR required: no. This applies the existing WebUI/extension platform boundary and changes local focus behavior.
WebUI /chat/agent now links to /acp-playground, the destination already exposed by Pages under Automation & Agents. The native extension still loads SidepanelAgent at /agent. The live approval banner records keyboard activation, focuses the next or previous matching action on removal, and returns focus to Session History after the final item. A simulated native messaging transport covers reachable and missing hosts, workspace selection and sending. A fixture AgentLoop emits the approval request without running filesystem tools. All 192 focused route, navigator, ACP, Agent and protocol tests passed.
Headless Chromium passed against the Next.js WebUI: the direct legacy URL and the existing Pages navigator both opened /acp-playground. Scoped shared and WebUI ESLint, Backlog normalization and whitespace passed. Bandit reported zero Python source lines in the touched TypeScript directories.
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
