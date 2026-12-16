---
id: TASK-16492
title: RPG WebUI - Play Solo with a linked AI GM
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Integrate the solo adventure view into /rpg with the existing saved campaigns, character chats, AI GM and gameplay tools.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Provide an explicit Play Solo entry with campaign and session selection, GM turns and proposal review.
- [x] #2 Keep character, scene, journal, rules, dice and tabletop state server-backed and validate the flow.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the session, roleplay and public party contracts in Docs/ADR/336-rpg-session-continuation.md, Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md. No new API or persistence rules. Design in Docs/Design/RPG-workspace-modes.md. Plan in Docs/superpowers/plans/2026-12-16-rpg-workspace-modes.md.
Working in codex/rpg-webui-modes from a30cb77277b. Preserve the account boundary and use the existing RPG service client.
From apps/tldw-frontend, ./node_modules/.bin/vitest run ../packages/ui/src/components/RPG/__tests__ --maxWorkers=1 --reporter=dot passed 124 tests in nine files. Chromium playwright test e2e/workflows/rpg-workspace.spec.ts --project=chromium --workers=1 passed 2 tests on the local Next.js /rpg page, covering mobile and a DM plus an invited player with API fixtures. Strict tsc and the strict TS ratchet passed all seven changed source components. Scoped ESLint and Prettier passed. Bandit found no Python files in these frontend directories. No live provider, real accounts or external database were used. Initial cold compilation and concurrent test timeouts resolved after warming /rpg and running the suite separately. No changes to application timeouts.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Integrated Play Solo on /rpg with linked AI GM enabled by default, manual play, existing proposal review and the live owner snapshot.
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
