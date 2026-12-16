---
id: TASK-16495
title: RPG live WebUI - Play Solo on PostgreSQL with a live AI GM
status: Done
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
- [x] #1 Send a solo action through the WebUI and verify a real AI GM reply and a recorded gameplay action.
- [x] #2 Check saved state on reload and record model, database and browser evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Live validation of the existing WebUI on codex/rpg-webui-modes at af532c6decd. Existing session, roleplay and projection contracts in Docs/ADR/336-rpg-session-continuation.md, Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md.
Test the integrated WebUI with PostgreSQL and the user-selected llama.cpp endpoint http://0.0.0.0:9931 for Solo. Enter the user-supplied opening through the DM account.
Play Solo linked a saved, resumable Harbor Guide chat. The rules lookup and action append succeeded. The completion returned HTTP 500. A provider call reproduced ChatConfigurationError for the exact http://0.0.0.0:9931 endpoint, which ADR-030 rejects as unspecified. The model reported RVN-Q8_0-multilingual-mtp.gguf. The 4dF roll of +1 persisted on reload. PostgreSQL retained the action with no new assistant reply. The live reply remains blocked pending approval of a loopback destination. Evidence in Docs/superpowers/evidence/TASK-16495/README.md. The first campaign requests returned 503 during cold initialization. They succeeded once the schema was ready. Only Markdown changed in the repository. Bandit is inapplicable to those files.
The approved loopback rerun with http://127.0.0.1:9931 resolved the earlier address blocker. Chromium 159 used a fresh profile with a 120-second request timeout and fresh PostgreSQL auth and content fixtures with default pool settings. A live llama.cpp response from RVN-Q8_0-multilingual-mtp.gguf reached Play Solo in 43.496 seconds. The server recorded HTTP 200 for the model request and complete-v2. The linked chat and 4dF roll of 0 survived reload. A second process matched both message IDs and their contents and verified one roll and resumability. Inline chat history cleared on reload, with the transcript retained in the linked chat. The default 10-second timeout was not validated for this generation. The local fixtures closed cleanly. See Docs/superpowers/evidence/TASK-16495/README.md. Only Markdown changed in the repository, so Bandit does not apply to the tracked changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Play Solo passed on PostgreSQL with the live llama.cpp GM at 127.0.0.1:9931. Verified the reply in the WebUI and checked the saved exchange and roll independently after reload. The report documents timing, the test profile timeout and the inline history limitation.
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
