---
id: TASK-16456
title: Link Persona shell reactions and negotiate scoped visual state calls
status: In Progress
labels:
- persona-visuals
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement both deferred plans from TASK-16449. Establish trusted owner binding, ephemeral rendering and opt-in provider admission for native character streams.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Owners can link and unlink a Persona for one character chat with scoped expiry and no replay.
- [ ] #2 Approved exact shell states react once under the existing timing and motion rules.
- [ ] #3 Native streaming supports explicitly shared expression IDs and one negotiated mode with safe text fallback.
- [ ] #4 Test browser and stream paths and record the ADRs, guide and verification.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. New owner binding and opt-in provider presentation contract. Governed by ADR-046, ADR-049, ADR-050, ADR-075 and ADR-149.
Open PR inventory reserves TASK-16454. ADRs 332 and 333 cover the view-only owner link and explicit provider negotiation.
ADR required: yes. Docs/ADR/332-persona-shell-links.md defines view-only owner binding. Docs/ADR/333-visual-state-tool.md requires explicit operator and per-view consent, a bounded header and fresh stream events. The backlog ID and ADR numbers were selected after checking open PRs. Base 65c268b503c.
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
