# RPG workspace modes implementation plan

**Goal** — Integrate Play Solo, Host a Game and Join a Game at the existing /rpg route.

**Design** — [RPG workspace modes](../../Design/RPG-workspace-modes.md). Use React, TypeScript, TanStack Query and the existing authenticated RPG client. Keep the Next.js wrapper and connection gate. Account changes must clear all three views.

**ADR check** — ADR required: no. Reuse Docs/ADR/345-rpg-session-continuation.md, Docs/ADR/346-rpg-roleplay-link.md and Docs/ADR/347-rpg-explicit-party-projection.md without changing existing contracts.

All component paths below are relative to apps/packages/ui/src/components/RPG. Run the RPG tests from apps/tldw-frontend with `bunx vitest run ../packages/ui/src/components/RPG/__tests__`.

- [x] **Stage 1 · TASK-16520.1** — Cover the mode selector and linked AI GM defaults in __tests__/RpgWorkspace.test.tsx and __tests__/RpgTurnComposer.test.tsx. Run red. Adapt RpgWorkspace.tsx, SessionJournal.tsx, SessionTools.tsx and RpgTurnComposer.tsx around the session snapshot. Verify continuation and proposal gates.
- [x] **Stage 2 · TASK-16520.2** — Test the owner feed, public event payload, private notes and archived state. Reuse PartyManager from SharedCampaign.tsx, separate its composer from grants and use a dedicated public transcript for host and guests. Verify stale and unconfirmed writes still use existing recovery.
- [x] **Stage 3 · TASK-16520.3** — Exercise the join-only layout and account reset. Reuse SharedCampaign.tsx for party polling, spectator gating and the tabletop action cursor. Verify public chat and loss of access.
- [x] **Stage 4 · Integration** — Run the focused suites, frontend checks and apps/tldw-frontend/e2e/workflows/rpg-workspace.spec.ts in Chromium. Review the responsive layout, record evidence on all three tasks and commit the work locally.

## Verification

From apps/tldw-frontend, ./node_modules/.bin/vitest run ../packages/ui/src/components/RPG/__tests__ --maxWorkers=1 --reporter=dot passed 124 tests in nine files. Chromium playwright test e2e/workflows/rpg-workspace.spec.ts --project=chromium --workers=1 passed 2 tests on the local Next.js /rpg page, covering mobile and a DM plus an invited player with API fixtures. Strict tsc and the strict TS ratchet passed all seven changed source components. Scoped ESLint and Prettier passed. Bandit found no Python files in these frontend directories. No live provider, real accounts or external database were used. Initial cold compilation and concurrent test timeouts resolved after warming /rpg and running the suite separately. No changes to application timeouts.
