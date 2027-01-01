---
id: TASK-15084
title: 'Follow up: unify character emotes with Persona Visual runtime states'
status: Done
labels:
- frontend
- persona-visuals
- follow-up
- emotes
priority: Medium
references:
- TASK-15083
- Docs/superpowers/specs/2026-12-12-shared-character-emote-buddy-states-design.md
documentation:
- Docs/superpowers/specs/2026-07-06-character-chat-streaming-emote-directives-design.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up after v1 character emote directives: evaluate and design a shared visual-state integration so character portraits, PersonaBuddy, and future agentic UIs can use a common set_emote/set_visual_state style runtime path instead of character-chat-only directive handling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Review existing persona visual runtime state handling and character mood image resolution for a shared boundary.
- [x] #2 Define how character emote states map to Persona Visual runtime/custom states without breaking existing character chat behavior.
- [x] #3 Define whether a future agentic UI tool should be set_emote or set_visual_state and how it coexists with text directives.
- [x] #4 Produce a focused design/plan before implementation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-12164 to TASK-15084 on 2026-10-31 (TASK-13960): TASK-12164 now names only "Fix active Backlog duplicate task ids found during MCP cleanup" (backlog/tasks/task-12164 - Fix-active-Backlog-duplicate-task-ids-found-during-MCP-cleanup.md). Before 2026-10-31 both tasks used TASK-12164; Docs/Development/Backlog_Task_Id_Renumbering.md lists every renumbered id.
Independent technical review approved the proposal. It covers the real native streaming and saved Roleplay production paths, existing conversation attachment and raster ownership, and bounded post-settlement presentation. Verified 14 local links, strict MkDocs and the Git whitespace check. This is a design and implementation plan, so runtime tests and Bandit are not applicable. Existing ADR-046, ADR-049 and ADR-149 govern the proposed boundaries. Any later provider-facing tool requires a separate ADR assessment.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered the shared visual-state design and implementation plan. Character portraits use the existing emote behavior through a scoped presentation request. An independently attached Buddy can show one bounded cue after a successful matching turn. The plan defines exact state mapping, stale-scope and accessibility behavior, and a future set_visual_state tool path.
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
