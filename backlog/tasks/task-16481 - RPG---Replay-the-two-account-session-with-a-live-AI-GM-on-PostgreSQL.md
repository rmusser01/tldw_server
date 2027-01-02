---
id: TASK-16481
title: RPG - Replay the two-account session with a live AI GM on PostgreSQL
status: Done
labels:
- rpg
- ai
- uat
dependencies:
- TASK-16527
references:
- Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replay a tabletop encounter using model-generated narration, two independently authenticated users and the PostgreSQL environment. Verify the rapid message and movement flow.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use a live model through the linked RPG workflow and verify its response and what the player sees.
- [x] #2 Exercise movement immediately after a post, reconnect, encounter play and revocation. Document results and any gaps.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow Docs/ADR/346-rpg-roleplay-link.md and Docs/ADR/347-rpg-explicit-party-projection.md.
Verified two live non-admin accounts on PostgreSQL 18.7 with local Ollama qwen2.5:0.5b through linked complete-v2 and the AI GM panel. The player posted and moved to D2 within 86 ms with two first-try HTTP 200s. Rejoined and rechecked after an API restart. Reviewed and published the live narration. A second session carried the sheets and board without messages or grants. Revocation cleared the shared UI and denied reads, writes and replay. The original finished with 20 events. Test evidence is recorded in the plan. Bandit covered the related backend changes. The model sometimes repeated details or proposed invalid changes. See TASK-16482 for the sustained polling timeout and TASK-16483 for fenced replies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed two rounds with the live PostgreSQL application and a real local model. The GM approved the public text manually. Unapproved suggestions stayed out of committed state.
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
