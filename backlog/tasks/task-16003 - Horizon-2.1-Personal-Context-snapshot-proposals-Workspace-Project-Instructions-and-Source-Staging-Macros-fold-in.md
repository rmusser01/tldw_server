---
id: TASK-16003
title: 'Horizon 2.1: Personal Context snapshot & proposals, Workspace Project Instructions,
  and Source Staging/Macros fold-in'
status: Done
labels:
- webui
- chat
- backend
- personal-context
dependencies:
- TASK-16002
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement H2.1 (X01, X04, X07-X08): backend GET /api/v1/personal-context/snapshot (agent-visible records with version fence & excluded counts), inline edit+accept on POST /proposals/{id}/review, read-only GET /api/v1/workspaces/{id}/instructions provenance route; frontend TldwApiClient personal-context domain, PersonalContextInspectorSection in Zone 4 Inspect->Context, and fold ChatWorkspace source staging (ContextStagingCard) & MacroStatusCard/MacroRunDetailDrawer into /chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 GET /api/v1/personal-context/snapshot and edit-on-accept proposal review pass pytest and Bandit
- [ ] #2 Zone 4 Inspector Context tab displays bounded Personal Context snapshot, pending proposals review, workspace Project Instructions provenance, and staged workspace sources
- [ ] #3 PlaygroundChat renders MacroStatusCard and MacroRunDetailDrawer for chat_macro messages
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed H2.1: Personal Context snapshot endpoint, inline edit-and-accept proposal review, read-only Workspace Project Instructions endpoint, frontend domain client & Inspector Context addons, ContextStagingCard token fix & fold-in, and PlaygroundChat MacroStatusCard/MacroRunDetailDrawer support. Verified with pytest (3/3), bandit (0 issues), and Vitest (13/13).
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
