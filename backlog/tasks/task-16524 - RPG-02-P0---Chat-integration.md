---
id: TASK-16524
title: RPG 02 P0 - Chat integration
status: Done
labels:
- rpg
- P0
dependencies:
- TASK-16517
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Connect saved roleplay conversations to structured RPG sessions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Link and unlink an owned roleplay chat with an owned session.
- [x] #2 Roleplay turns use current session context and support recording changes with explicit review.
- [x] #3 Cover unrelated chats, missing or deleted conversations, retries and access isolation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 2 of 12. Dependencies track the requested delivery order.
ADR required: yes. Docs/ADR/346-rpg-roleplay-link.md proposes opt-in state at dispatch and explicit review for proposed chat changes. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md.
ADR required: yes. Docs/ADR/346-rpg-roleplay-link.md governs per-turn context and receipt ownership. Verification: Python 3.12 pytest tldw_Server_API/tests/Chat_NEW/integration/test_roleplay_resume_completion.py -k "rpg_linked or unchanged_protected or foreign_owner". TestClient with a mocked provider covered a linked turn, retry, review, unlink and inaccessible chat. Regenerated OpenAPI. Ruff, git diff --check and Bandit on the changed application code passed.
Follow-up review found an unlink race during provider setup and proposal creation. Verify both boundaries and turn-specific consent before closing.
Recheck the link immediately before provider dispatch and inside proposal creation. Both races failed before the change. Seven integration tests passed, including ordinary, deleted and unrelated chat cases. Stopped a combined suite after its first failure. Fixed unused session metadata leaking into the ordinary preparation shape and reran the specific contract test on SQLite and PostgreSQL, both passed. No Bandit issues, Ruff clean.
Previously TASK-16462 on the local RPG branch. Renumbered during integration to avoid an open PR collision.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Connect saved character completions to an explicit owned RPG session and allow reviewable changes from a persisted reply.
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
