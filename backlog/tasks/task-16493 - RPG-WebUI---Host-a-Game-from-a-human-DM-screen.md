---
id: TASK-16493
title: RPG WebUI - Host a Game from a human DM screen
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give session owners a dedicated live public table alongside separate private preparation, party access and encounter tools.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show party messages, host narration, party grants and the interactive board in a DM workspace.
- [x] #2 Keep private notes and proposals separate from public actions and cover publishing and read-only behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the session, roleplay and public party contracts in Docs/ADR/336-rpg-session-continuation.md, Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md. No new API or persistence rules. Design in Docs/Design/RPG-workspace-modes.md. Plan in Docs/superpowers/plans/2026-12-16-rpg-workspace-modes.md.
Working in codex/rpg-webui-modes from a30cb77277b. Preserve the account boundary and use the existing RPG service client.
From apps/tldw-frontend, ./node_modules/.bin/vitest run ../packages/ui/src/components/RPG/__tests__ --maxWorkers=1 --reporter=dot passed 124 tests in nine files. Chromium playwright test e2e/workflows/rpg-workspace.spec.ts --project=chromium --workers=1 passed 2 tests on the local Next.js /rpg page, covering mobile and a DM plus an invited player with API fixtures. Strict tsc and the strict TS ratchet passed all seven changed source components. Scoped ESLint and Prettier passed. Bandit found no Python files in these frontend directories. No live provider, real accounts or external database were used. Initial cold compilation and concurrent test timeouts resolved after warming /rpg and running the suite separately. No changes to application timeouts.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Integrated Host a Game with public narration, a reviewable scene title draft, private journal, per-session access and the existing game tools.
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
