---
id: TASK-16495
title: RPG live WebUI - Play Solo on PostgreSQL with a live AI GM
status: In Progress
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise the integrated Play Solo view with a real saved character and model on an isolated PostgreSQL-backed multi-user server.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Send a solo action through the WebUI and verify a real AI GM reply and a recorded gameplay action.
- [x] #2 Check saved state on reload and record model, database and browser evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Live validation of the existing WebUI on codex/rpg-webui-modes at af532c6decd. Existing session, roleplay and projection contracts in Docs/ADR/336-rpg-session-continuation.md, Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md.
Test the integrated WebUI with PostgreSQL and the user-selected llama.cpp endpoint http://0.0.0.0:9931 for Solo. Enter the user-supplied opening through the DM account.
Play Solo linked a saved, resumable Harbor Guide chat. The rules lookup and action append succeeded. The completion returned HTTP 500. A provider call reproduced ChatConfigurationError for the exact http://0.0.0.0:9931 endpoint, which ADR-030 rejects as unspecified. The model reported RVN-Q8_0-multilingual-mtp.gguf. The 4dF roll of +1 persisted on reload. PostgreSQL retained the action with no new assistant reply. The live reply remains blocked pending approval of a loopback destination. Evidence in Docs/superpowers/evidence/TASK-16495/README.md. The first campaign requests returned 503 during cold initialization. They succeeded once the schema was ready. Only Markdown changed in the repository. Bandit is inapplicable to those files.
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
