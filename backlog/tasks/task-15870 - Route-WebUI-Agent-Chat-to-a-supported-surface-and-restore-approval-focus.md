---
id: TASK-15870
title: Route WebUI Agent Chat to a supported surface and restore approval focus
status: Done
labels:
- webui
- agent
- accessibility
references:
- https://github.com/rmusser01/tldw_server/pull/3839
- https://github.com/rmusser01/tldw_server/pull/3732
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
PR #3839 is open against dev. The extension transport was simulated for both host states. No installed OS native host or live model was required for these regression checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The legacy web entry now reaches ACP Playground through the same destination as the existing page navigator. Resolving individual native approvals returns keyboard focus predictably. Implementation and regression evidence for TASK-15723.115 and TASK-15723.544 are linked in PR #3839.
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
