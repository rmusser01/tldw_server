---
id: TASK-16499
title: RPG WebUI - Restore linked Solo conversation inline after reload
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replay the saved owner conversation in Play Solo using the existing character chat history. Keep GM instructions and serialized event payloads out of the transcript.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Restore saved actions and narration in order on reload without duplicate turns or repeated state changes.
- [x] #2 Cover history errors, session or chat changes and user-visible rendering with regression tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md. Preserve existing chat ownership, session context, permissions and storage. No new durable architecture rule.
Plan in Docs/superpowers/plans/2026-12-16-rpg-solo-continuity.md. Reproduce the reported issues, verify the two WebUI changes, and replay on a fresh default Chromium profile against the loopback llama.cpp model and PostgreSQL.
The previous component only rendered in-memory turns. Read up to 50 recent global owner messages from the linked chat, reconcile against receipt IDs, and render saved actions, evidence, narration and rolls as inert text. Read errors expose Retry. Updated Docs/Design/RPG-workspace-modes.md. The restored transcript and unique database rows were verified by TASK-16500. All four new history tests passed with defaults. Combined RPG and timeout suite passed 144 of 149 with default settings. Four Vitest timeouts and one Testing Library timeout recurred under load in existing workspace, sheets and map cases. All five passed with temporary 30-second Vitest and 10-second Testing Library waits, with no edits to test deadlines or browser settings. Scoped ESLint, Prettier, strict tsc, and the strict TS ratchet on the four touched sources passed. Bandit scanned the UI directories and found no Python files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restore saved character conversation inline on Play Solo reload and read-only sessions, filtering model instructions and preventing duplicate display or replay of historical changes.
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
