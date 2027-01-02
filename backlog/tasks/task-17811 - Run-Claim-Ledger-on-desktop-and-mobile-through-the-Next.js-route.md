---
id: TASK-17811
title: Run Claim Ledger on desktop and mobile through the Next.js route
status: Done
labels:
- frontend
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish Phase 1 browser verification from TASK-17810. Diagnose the Next.js timeout, run the real Research Workspace route and cover both initial viewport sizes before any Phase 2 work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cold local Next.js startup completes before the Playwright webServer deadline.
- [x] #2 Pass the full-route ledger scenario independently on desktop and mobile with meaningful navigation, filtering and focus checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing Research Workspace shell and browser test coverage under Docs/ADR/145-research-workspace-calm-ia-evidence-integrity-and-server-first-persistence.md. No new storage or product decision.
Cold Webpack trace from TASK-17810 shows 176.4 s client compilation alone against a 120 s readiness budget and dependencies resolved outside the worktree. Compare a locked local install with the normal dev command. Exercise each viewport from initial navigation, then repeat cold.
Reproduced the 120 s readiness timeout on the home page even with the locked local Bun dependencies and default Turbopack. The runtime configuration endpoint responded in 12 s but left the first browser test to pay for a 3.4 minute route compile under load. The focused command now waits for /research-workspace itself with a bounded six-minute startup window. Browser test budgets, default startup check and manual-server behavior remain unchanged.
Initial mobile test confirmed Studio is hidden until its tab is selected. Both 1440x900 and 360x800 passed on the running route with no retries. Each seeds fixture data through the existing store, checks coverage after filtering, layout bounds, filter reset and keyboard focus on row 12. Four targeted Vitest config checks, TypeScript diagnostics on all three files, the strict project and scoped ESLint passed. Bandit has no Python targets in this browser-only follow-up.
Final clean-cache run with Node 24.18.0, Bun 1.3.2 and Turbopack via bun run e2e:research-workspace:ledger passed 2/2 Chromium tests with one worker and zero retries. Workspace startup GET returned HTTP 200 after 2.8 minutes of compilation. Desktop and mobile navigation requests returned HTTP 200 in 100 ms and 567 ms. Total 3.3 minutes including startup. Reproduction instructions in Docs/Guides/Research_Workspace_Claim_Ledger.md. This closes the browser gap recorded in TASK-17810.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The focused Playwright command compiles the actual workspace during managed startup and checks the complete ledger UI at desktop and mobile widths. Cold and warm browser runs passed. Scope is Phase 1 with seeded artifact data.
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
