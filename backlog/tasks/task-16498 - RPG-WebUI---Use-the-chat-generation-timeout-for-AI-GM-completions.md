---
id: TASK-16498
title: RPG WebUI - Use the chat generation timeout for AI GM completions
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16495 needed a temporary browser timeout to finish a 43-second turn. Fix character completion timeout selection without changing the general browser deadline.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Character completions use the chat generation budget with default settings and honor explicit chat and request-level overrides.
- [x] #2 Cover slow completions and verify ordinary browser requests still use the general timeout.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md. Preserve existing chat ownership, session context, permissions and storage. No new durable architecture rule.
Plan in Docs/superpowers/plans/2026-12-16-rpg-solo-continuity.md. Reproduce the reported issues, verify the two WebUI changes, and replay on a fresh default Chromium profile against the loopback llama.cpp model and PostgreSQL.
The character complete-v2 path missed the generation timeout. Four red cases reproduced the 10-second cutoff. All 21 request-timeout tests now pass, including general requests, query strings and overrides. Frontend strict TypeScript and shared UI ESLint passed. Bandit scanned the touched UI directories and found no Python files. Live validation is tracked separately in TASK-16500.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the existing 120-second generation budget for character completion, honor explicit chat and per-call timeouts, and retain the 10-second ordinary default.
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
