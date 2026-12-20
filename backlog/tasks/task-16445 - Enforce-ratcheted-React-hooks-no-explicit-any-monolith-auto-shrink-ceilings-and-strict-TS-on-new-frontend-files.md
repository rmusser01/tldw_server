---
id: TASK-16445
title: Enforce ratcheted React hooks, no-explicit-any, monolith auto-shrink ceilings,
  and strict TS on new frontend files
status: Done
labels:
- ci
- frontend
- eslint
- typescript
- ratchet
- adr
references:
- Docs/superpowers/specs/2026-12-13-frontend-hooks-strict-ts-monolith-ratchets-design.md
- Docs/superpowers/plans/2026-12-13-frontend-hooks-strict-ts-monolith-ratchets.md
- Docs/ADR/325-frontend-hooks-monolith-and-strict-ts-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track B of inner-loop engineering guardrails (ADR-325): promote react-hooks/set-state-in-effect, react-hooks/immutability, react-hooks/refs, and @typescript-eslint/no-explicit-any to error with bulk-suppression ratchets in eslint-suppressions.packages-ui.json, add an auto-shrink ceiling ratchet for frozenUiFiles monoliths in check-shared-hooks.mjs, expand tsconfig.strict.json, and enforce strict TypeScript on newly added frontend TS/TSX files via check-strict-ts-ratchet.mjs in frontend-required.yml.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 eslint.config.mjs promotes react-hooks/set-state-in-effect, react-hooks/immutability, react-hooks/refs, and @typescript-eslint/no-explicit-any to error with pre-existing violations frozen in eslint-suppressions.packages-ui.json and -- <reason> required on inline disables
- [x] #2 check-shared-hooks.mjs enforces tight ceilings on frozenUiFiles (failing when a monolith has shrunk below its declared max-lines ceiling) and all current ceilings are tightened
- [x] #3 apps/tldw-frontend/scripts/check-strict-ts-ratchet.mjs enforces strict TypeScript (0 errors) on newly added TS/TSX files in packages/ui/src and tldw-frontend/pages, wired as a blocking step in frontend-required.yml
- [x] #4 tsconfig.strict.json preserves existing security boundaries and adds strict-clean shared boundary utilities
- [x] #5 ADR-325 written and Vitest, check-shared-hooks, frontend lint, both TypeScript projects and CI workflow contracts pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/320-frontend-hooks-monolith-and-strict-ts-ratchets.md.
Renumbered from TASK-16427 to TASK-16445 (and ADR-320 to ADR-325) to avoid collisions with open PRs.
Review of https://github.com/rmusser01/tldw_server/pull/5126 reproduced the five TS2353 errors in job 151458266661. Documented the options shape so TypeScript recognizes the required checkout and the optional overrides without changing the command or weakening the tests. Full nonincremental typecheck and strict project passed, 45 Vitest and 20 workflow tests passed. Shared lint passed across 6,880 files with 5,867 frozen findings. Clean tracked export had zero lint errors and the existing 196 warnings. A local untracked Next output directory caused unrelated lint errors before isolation. Node syntax passed. Bandit covers Python only and reported test assertions in the workflow tests. Docs/ADR/325-frontend-hooks-monolith-and-strict-ts-ratchets.md still governs. Wait for #5125 and recheck hosted CI.
After #5125 landed, rebased #5126 on 50767a3e7be and preserved ADR-324 alongside ADR-325. Matched the existing source with eight lower suppression counts and tightened Sidepanel by six lines. Documented the three lines added by #5065 in Playground before this baseline was in place. A terminated compiler reporting only a legacy diagnostic reproduced a false pass. Treat a signal as an incomplete check. Verified 46 rule cases, both TypeScript projects, no new import cycles, 277 contract and tracker checks and both Python ratchets. Clean source lint across 6,886 shared files retained 5,850 existing suppressions. Frontend lint had zero errors and 196 warnings in a clean export. Untracked Next.js types in an older build folder were outside this source export. Bandit found only test assertions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Track B frontend static inner-loop guardrails (ADR-325): promoted react-hooks/set-state-in-effect, react-hooks/immutability, react-hooks/refs, and @typescript-eslint/no-explicit-any to error across packages/ui/src and tldw-frontend/pages with 5,867 pre-existing errors frozen in eslint-suppressions.packages-ui.json and -- <reason> required on inline disables; added auto-shrink monolith ceiling enforcement for frozenUiFiles in check-shared-hooks.mjs and tightened 354 lines of slack across all 5 chat monoliths; expanded tsconfig.strict.json from 5 to 16 security/storage boundary modules; added fail-closed check-strict-ts-ratchet.mjs enforcing strict: true (0 errors) on newly added frontend TS/TSX files and wired it into frontend-required.yml. Verification: 45/45 Vitest tests passed (check-shared-hooks + check-strict-ts-ratchet), check-shared-hooks.mjs passed across 6,880 files (0 failures), eslint --quiet . passed, tsc --project tsconfig.strict.json passed, 276/276 Python CI workflow & backlog contract tests passed.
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
