---
id: TASK-16500
title: RPG WebUI - Replay Solo on PostgreSQL with default browser timeouts
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Rerun TASK-16495 through the integrated WebUI using the live llama.cpp service at http://127.0.0.1:9931, fresh PostgreSQL fixtures and no browser timeout overrides.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify a live AI GM response and a recorded roll with default request settings.
- [x] #2 Verify the inline exchange and roll after reload and confirm persistence independently. Record browser evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md. Preserve existing chat ownership, session context, permissions and storage. No new durable architecture rule.
Plan in Docs/superpowers/plans/2026-12-16-rpg-solo-continuity.md. Reproduce the reported issues, verify the two WebUI changes, and replay on a fresh default Chromium profile against the loopback llama.cpp model and PostgreSQL.
Live Chromium 159.0.8154.6 passed against PostgreSQL 18.6 and the real llama.cpp service at http://127.0.0.1:9931. Fresh profile had no request or chat timeout overrides. Default pool settings. The browser received a saved reply in 63.639 seconds including a 56.850-second completion. Reload restored the action, narration and +1 Fate roll once each. Independent reads matched both message IDs, the content and roll event 3. Evidence in Docs/superpowers/evidence/TASK-16500/README.md. The initial readiness wait expired before the API listened. A background usage rollup timed out during startup and was outside gameplay verification. Test services and fixtures were closed. Bandit does not apply to the evidence document.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified the default-profile Solo flow end to end with a live AI GM and independent PostgreSQL reads, including inline history after reload.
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
