---
id: TASK-16699
title: Expose current Chat history rows during search and workspace trials (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The main Chat sidebar visually highlights the open server chat without exposing its current state to assistive technology. Preserve search and density when clearing the archive filter, and identify explicit archived results correctly.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Current markers follow the open chat across row changes and remain distinct from bulk selection.
- [x] #2 Exercise search, density, archive filtering and focus return in a real WebUI sidebar.
- [x] #3 Run relevant history tests, frontend gates and record keyboard evidence.
- [x] #4 Archived search results with an explicit archived state read Archived instead of In progress. Keep the existing lifecycle status on locally archived rows.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Inspection corrected the initial scope. The Option drawer has showLocalChats=false and already marks its open server row. The main sidebar local list also has aria-current. Only ServerChatRow needs the marker. The running browser exposed a related state mismatch in the same rows when filtering archived chats.
ADR required: no. Reflect existing open-chat and archived state through shared history components. No storage or API changes. New tests failed on missing aria-current and on both cases of archived falling back to In progress. From apps/packages/ui, vitest run src/components/Common/ChatSidebar/__tests__ Sidebar.server-only-history.test.tsx WorkspaceFilterChips WorkspaceListDensity --maxWorkers=2 passed 253/253 and bunx vitest run chat-notes-color-classes.guard.test.ts passed 22/22. In apps/tldw-frontend, playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'saved Chat keeps' passed 2/2 at 1440 and 390 px using fixture search responses and seeded open ID. Shared lint, strict tsc and ratchet, copy lint, diff checks and scoped tsc -p /private/tmp/probe699.json with jest-dom matchers passed. Trial flags remain off by default. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Mark the open server chat independently of bulk selection. Present explicit archived history accurately. Check focus return, current status, search and compact spacing through archive filtering.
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
