---
id: TASK-16037
title: 'Phase 3A: Build Multi-Persona Companions Roster, Global Default/Pinned controls,
  single-slot Buddy toggle, and Quick-Ask handoff'
status: Done
labels:
- webui
- ux
- persona
- buddy
- phase-3
dependencies:
- TASK-16036
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address P0-3, P0-4, and Product Decisions #1, #2, and #6: model 1 Global Default Persona plus optional Pinned Role/Workspace Personas (capped at 4 visible on Home + View all N in Persona Garden), with 1-click Set as default, Pin/Unpin, workspace-binding tags, nudge count filtering Action Center, explicit Pin as floating Buddy toggle enforcing max 1 active floating shell Buddy, and Manage Buddy & Persona modal access. Add 1-line Quick-Ask composer (Ask [Persona]...) handing off directly into /chat with the selected Persona and prompt pre-populated. Fix /companion/conversation so SidepanelPersona loads the persona catalog and allows switching personas.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Home Companions panel adapts cleanly for 0, 1, and 2-5+ Personas (max 4 visible + View all N in Persona Garden link)
- [x] #2 Users can Set as default, Pin/Unpin role/workspace Personas, see workspace bindings, and click a Persona nudge badge to filter Action Center
- [x] #3 Pin as floating Buddy toggles single-slot floating shell Buddy attachment via buddies API while keeping advanced artwork options in BuddyManagementModal
- [x] #4 1-line Quick-Ask input hands off prompt + chosen Persona cleanly into /chat (PlaygroundForm) without clobbering unsaved drafts; /companion/conversation supports Persona selection
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (governed by Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md).
Governing ADR renumbered to Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md (TASK-16032).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Phase 3A: created companion-roster store (1 Global Default + Pinned/Workspace-bound Personas, capped at 4 visible + View all N in Persona Garden), useHomeCompanions hook enforcing max 1 active floating shell Buddy via putBuddyAttachment/detachBuddy with BuddyManagementModal fallback, CompanionsPanel with Set as default, Pin/Unpin, Pin as floating Buddy toggle, nudge badge filtering Action Center, and 1-line Quick-Ask form using tab-owned media-chat-handoff pre-selecting Persona in PlaygroundForm. Verified 5 Vitest files (10 tests) passing.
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
