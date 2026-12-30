# Track B: Frontend Hooks, `no-explicit-any`, Monolith Auto-Shrink, and Strict TS Ratchets Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Promote React hooks (`set-state-in-effect`, `immutability`, `refs`) and `@typescript-eslint/no-explicit-any` to ratcheted ESLint errors, enforce tight auto-shrink ceilings on `frozenUiFiles` monoliths, expand `tsconfig.strict.json`, and block strict TS errors on newly added frontend TS/TSX files.

**Architecture:** Extend `eslint.config.mjs` and `check-shared-hooks.mjs` (using ESLint 9 bulk suppressions and exact code-line counting), add a pure-Node `check-strict-ts-ratchet.mjs` script that compiles newly added files against a temporary `strict: true` tsconfig, and wire it into `frontend-required.yml`.

**Tech Stack:** Node.js, ESLint 9 (`eslint-plugin-react-hooks`, `@typescript-eslint`), TypeScript 5.6 (`tsc`), Vitest, GitHub Actions.

**Spec:** `Docs/superpowers/specs/2026-12-13-frontend-hooks-strict-ts-monolith-ratchets-design.md`

## Global Constraints

- Preserve `frontend-required.yml` exact commands for `"Run shared UI lint and hook enforcement"` (`node scripts/check-shared-hooks.mjs`) and `"Run strict shared-boundary typecheck"` (`bunx tsc --project tsconfig.strict.json`).
- Keep `react-hooks/purity`, `react-hooks/static-components`, and `react-hooks/use-memo` unfreezable.
- Keep `bun run lint` in `apps/tldw-frontend` passing cleanly.
- Fail closed on unreachable `--base` refs or `tsc` crashes in `check-strict-ts-ratchet.mjs`.

---

### Task 1: Promote 4 ESLint Rules & Add Auto-Shrink Monolith Ceiling Check

**Files:**
- Modify: `apps/tldw-frontend/eslint.config.mjs`
- Modify: `apps/tldw-frontend/scripts/check-shared-hooks.mjs`
- Modify: `apps/tldw-frontend/eslint-suppressions.packages-ui.json`
- Modify: `apps/tldw-frontend/package.json` (if needed so `lint` stays green with suppressions or clean scoping)
- Modify: `apps/tldw-frontend/scripts/__tests__/check-shared-hooks.test.ts`

- [ ] **Step 1:** Add failing Vitest cases in `check-shared-hooks.test.ts` for the 4 newly ratcheted rules (un-suppressed violation fails, frozen legacy count passes, growth fails, stale count fails, inline disable without `-- <reason>` fails) and stale monolith ceiling detection.
- [ ] **Step 2:** Run Vitest on `check-shared-hooks.test.ts` — verify FAIL.
- [ ] **Step 3:** Export `frozenUiFiles` and promote `react-hooks/set-state-in-effect`, `react-hooks/immutability`, `react-hooks/refs`, and `@typescript-eslint/no-explicit-any` to `"error"` in `eslint.config.mjs`. Implement ratcheted-rule verification and tight monolith ceiling checks in `check-shared-hooks.mjs`.
- [ ] **Step 4:** Tighten any slack `frozenUiFiles` ceilings in `eslint.config.mjs` and regenerate `eslint-suppressions.packages-ui.json` for pre-existing legacy violations.
- [ ] **Step 5:** Run `check-shared-hooks.test.ts`, `node scripts/check-shared-hooks.mjs`, and `eslint .` — verify PASS.

### Task 2: Strict TypeScript New-File Ratchet & `tsconfig.strict.json` Expansion

**Files:**
- Create: `apps/tldw-frontend/scripts/check-strict-ts-ratchet.mjs`
- Create: `apps/tldw-frontend/scripts/__tests__/check-strict-ts-ratchet.test.ts`
- Modify: `apps/tldw-frontend/tsconfig.strict.json`
- Modify: `.github/workflows/frontend-required.yml`
- Modify: `tldw_Server_API/tests/CI/test_frontend_required_workflow.py`

- [ ] **Step 1:** Write failing Vitest tests in `check-strict-ts-ratchet.test.ts` covering new strict-clean file, new strict-dirty file, modified legacy file ignored, and unreachable base fail-closed.
- [ ] **Step 2:** Run Vitest on `check-strict-ts-ratchet.test.ts` — verify FAIL.
- [ ] **Step 3:** Implement `apps/tldw-frontend/scripts/check-strict-ts-ratchet.mjs`.
- [ ] **Step 4:** Expand `tsconfig.strict.json` with strict-clean shared boundary utilities and verify `tsc --project tsconfig.strict.json` passes with 0 errors.
- [ ] **Step 5:** Wire `Run strict TypeScript ratchet on new frontend files` into `.github/workflows/frontend-required.yml` and add a contract test in `tldw_Server_API/tests/CI/test_frontend_required_workflow.py`.

### Task 3: Full Verification & Commit

- [ ] **Step 1:** Run `node scripts/check-shared-hooks.mjs`, `eslint .`, `tsc --project tsconfig.strict.json`, `check-strict-ts-ratchet.mjs --base origin/dev`, and Vitest suites.
- [ ] **Step 2:** Run Python CI workflow contracts (`test_frontend_required_workflow.py`, `test_license_first_workflow_contracts.py`, `test_release_workflow_contracts.py`, `test_backlog_task_format_ratchet.py`).
- [ ] **Step 3:** Finalize `TASK-16445` via `backlog-py` and commit on `feat/track-b-frontend-hooks-strict-ts`.
