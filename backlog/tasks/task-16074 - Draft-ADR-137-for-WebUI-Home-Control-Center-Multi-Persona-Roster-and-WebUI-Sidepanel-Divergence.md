---
id: TASK-16074
title: Draft ADR-137 for WebUI Home Control Center, Multi-Persona Roster, and WebUI/Sidepanel
  Divergence
status: Done
labels:
- webui
- ux
- architecture
- adr
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Record the durable architectural decisions governing the redesigned WebUI Home Control Center (/), Multi-Persona Companions Roster (1 Global Default + pinned role/workspace Personas + single active floating Buddy toggled from Home + 1-line Quick-Ask handoff), decoupling Home/Notifications/Automations/Personas from Personalization opt-in, restoring /companion as Companion Memory & Goals, and breaking flat layout parity between WebUI and the browser extension sidepanel while sharing headless hooks and atomic primitives.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md created from 000-template.md with clear Decision, Context, Alternatives, and Consequences
- [x] #2 Docs/ADR/README.md index updated with ADR-096
- [x] #3 Implementation plan written in IMPLEMENTATION_PLAN_home_control_center.md linking ADR-096 and all follow-on backlog tasks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes. ADR path: Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md. Reason: Establishes durable WebUI/extension layout divergence, route ownership (/ vs /companion), Personalization gating boundaries, and Multi-Persona default/Buddy ownership.
Renumbered above origin/dev and open PRs before PR against dev (ADR-137).
Renumbered from TASK-16032 to avoid collision with origin/dev TASK-16032.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Created Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md and indexed it in Docs/ADR/README.md.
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
