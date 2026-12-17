# Track B: Frontend React Hooks, `no-explicit-any`, Monolith Auto-Shrink, and Strict TS Ratchets

**Status:** Approved
**Date:** 2026-12-13
**Task:** `TASK-16445`
**ADR check:** `ADR required: yes` — `Docs/ADR/325-frontend-hooks-monolith-and-strict-ts-ratchets.md` establishes durable frontend linting, monolith ceiling tightening, and new-file strict TypeScript gates enforced on `frontend-required.yml`.

---

## 1. Problem & Goal

On `origin/dev`, `apps/tldw-frontend/eslint.config.mjs` and `apps/tldw-frontend/tsconfig.json` leave four high-leverage guardrails off or advisory:
1. Three React Compiler / Hooks correctness rules (`react-hooks/set-state-in-effect`, `react-hooks/immutability`, `react-hooks/refs`) are `"off"`, and `@typescript-eslint/no-explicit-any` is `"warn"`.
2. `frozenUiFiles` caps growth on 5 chat monoliths, but allows ceilings to stay loose whenever code is extracted, creating hidden headroom for future growth.
3. Both `apps/tldw-frontend/tsconfig.json` and `apps/packages/ui/tsconfig.json` run with `"strict": false`, while `tsconfig.strict.json` covers only 5 utility files—so brand-new TS/TSX modules still land without `strict: true` checking.

**Goal:** Promote all four ESLint rules to `"error"` using the existing ESLint bulk-suppression ratchet (`eslint-suppressions.packages-ui.json`), enforce tight auto-shrink ceilings on `frozenUiFiles` inside `check-shared-hooks.mjs`, expand `tsconfig.strict.json` with strict-clean shared utilities, and block strict TypeScript errors in newly added frontend TS/TSX files via `check-strict-ts-ratchet.mjs`.

---

## 2. Global Constraints

- **Preserve existing CI contract pins:**
  - `frontend-required.yml` step `"Run shared UI lint and hook enforcement"` keeps exact command `node scripts/check-shared-hooks.mjs`.
  - `frontend-required.yml` step `"Run strict shared-boundary typecheck"` keeps exact command `bunx tsc --project tsconfig.strict.json` and retains all 5 existing security-boundary includes.
  - `frontend-required.yml` step `"Run WebUI typecheck"` keeps `bun run typecheck --incremental false`.
- **Keep `bun run lint` (`eslint .`) green:** Rules promoted to `"error"` that have legacy debt in `apps/tldw-frontend/` must either be scoped to `packages/ui/src/**` + `pages/**` (with `eslint-suppressions.packages-ui.json` applied cleanly) or have `bun run lint` honor suppressions / zero legacy violations in `apps/tldw-frontend`.
- **No weakening of clean hook rules:** `react-hooks/purity`, `react-hooks/static-components`, and `react-hooks/use-memo` remain `unfreezable` (0 tolerance).
- **Fail-closed:** `check-strict-ts-ratchet.mjs` fails closed on unreachable `--base` refs or non-parseable `tsc` crashes.

---

## 3. Architecture & Components

### 3.1 Ratcheted React Hooks & `no-explicit-any` (`eslint.config.mjs` + `check-shared-hooks.mjs`)
- In `apps/tldw-frontend/eslint.config.mjs`:
  - Promote `react-hooks/set-state-in-effect`, `react-hooks/immutability`, `react-hooks/refs`, and `@typescript-eslint/no-explicit-any` to `"error"` for `packages/ui/src/**` and `tldw-frontend/pages/**` (keeping `bun run lint` in `apps/tldw-frontend` green by passing `--suppressions-location eslint-suppressions.packages-ui.json` or scoping cleanly—verified empirically before finalizing).
  - Export `frozenUiFiles` alongside `frozenUiFilePaths`.
- Regenerate `apps/tldw-frontend/eslint-suppressions.packages-ui.json` so all pre-existing violations for those 4 rules in `packages/ui/src` and `tldw-frontend/pages` are frozen at their exact current counts.
- In `apps/tldw-frontend/scripts/check-shared-hooks.mjs`:
  - Define `ratchetedHookRules = ['react-hooks/set-state-in-effect', 'react-hooks/immutability', 'react-hooks/refs']` and `ratchetedTypeRules = ['@typescript-eslint/no-explicit-any']`.
  - Verify all `hookRules`, `ratchetedHookRules`, and `ratchetedTypeRules` remain enabled as `"error"` (`severity === 2`) in ESLint config for every linted file.
  - Add `ratchetedHookRules` and `ratchetedTypeRules` to `reasonedRules` so any inline `eslint-disable` comment requires `-- <reason>`.
  - Keep `ratchetedHookRules` and `ratchetedTypeRules` freezable via `eslint-suppressions.packages-ui.json` (existing stale-suppression check automatically enforces monotonic shrink).

### 3.2 Monolith Auto-Shrink Ceiling Ratchet (`check-shared-hooks.mjs`)
- Export `frozenUiFiles` from `eslint.config.mjs`: `{ [relativePathFromUiSrc]: [maxFileLines, maxFunctionLines] }`.
- In `check-shared-hooks.mjs`, add `checkFrozenUiCeilings({ appsRoot, frozenFiles })`:
  - For each file in `frozenFiles` that exists under `appsRoot/packages/ui/src/`:
    - Count non-blank, non-comment code lines using the exact comment/blank-line rules ESLint's `max-lines` uses (using `@typescript-eslint/parser` token/comment spans or ESLint's `SourceCode`!). Using ESLint's own `SourceCode` (via a tiny custom/inline measurement or `espree`/`tsParser` with `comment: true, loc: true`) guarantees 100% parity with ESLint's `max-lines: { skipBlankLines: true, skipComments: true }`!
    - If `actualLines < declaredMaxLines`, report a failure: `Stale monolith ceiling: <file> is now <actualLines> code lines (<declaredMaxLines> ceiling); tighten frozenUiFiles in apps/tldw-frontend/eslint.config.mjs`.
  - Tighten any currently slack file ceilings in `eslint.config.mjs` to their exact current code-line counts on `origin/dev`.

### 3.3 Strict TypeScript Ratchet (`check-strict-ts-ratchet.mjs` + `tsconfig.strict.json`)
- Expand `apps/tldw-frontend/tsconfig.strict.json` with additional strict-clean shared utility/service files under `../packages/ui/src/utils/` and `../packages/ui/src/services/tldw/` while keeping all 5 existing security-boundary includes untouched.
- Add `apps/tldw-frontend/scripts/check-strict-ts-ratchet.mjs`:
  - CLI: `node scripts/check-strict-ts-ratchet.mjs [--base <sha>] [--head <sha>] [--files <path...>]`.
  - Discovers **newly added** `.ts`/`.tsx` files (`git diff --name-only --diff-filter=A <merge-base>...<head>` + untracked locally when `--head` omitted) under `apps/packages/ui/src/` and `apps/tldw-frontend/pages/`, excluding tests (`__tests__/`, `*.test.*`, `*.spec.*`), `.d.ts`, and `public/`/`vendor/`.
  - If no new scoped TS/TSX files exist, prints a clear summary and exits `0`.
  - Otherwise writes a temporary `tsconfig` inside `apps/tldw-frontend/.tmp-strict-ratchet-*.json` (cleaned up in `finally`) extending `./tsconfig.json` with `"strict": true, "noEmit": true, "incremental": false` and `include` covering the new files + required ambient `.d.ts` declarations (`next-env.d.ts`, `vite-env.d.ts`, `../packages/ui/src/ambient.d.ts`, `../packages/ui/src/types/epubjs.d.ts`, `../packages/ui/src/wxt-augment.d.ts`).
  - Runs `tsc --noEmit --pretty false --project <tmpConfig>`, filters diagnostics to the newly added file paths (so strict errors inside imported legacy files do not fail the new file!), and exits non-zero if any strict error occurs in a newly added file (or if `tsc` crashes without parseable diagnostics).
- Wire into `.github/workflows/frontend-required.yml` right after `Run strict shared-boundary typecheck` as a blocking step (`if: inputs.tldw_frontend_changed == 'true'`, working-directory `apps/tldw-frontend`).

---

## 4. Verification & Testing Plan

- Extend `apps/tldw-frontend/scripts/__tests__/check-shared-hooks.test.ts` to test:
  - All 4 newly promoted rules reject un-suppressed violations, accept frozen legacy counts, reject growth above frozen counts, reject stale counts, and require `-- <reason>` on inline disables.
  - Stale monolith ceiling check fails when a frozen file is smaller than its declared ceiling and passes when tight.
- Create `apps/tldw-frontend/scripts/__tests__/check-strict-ts-ratchet.test.ts` testing:
  - Newly added strict-clean `.ts` file passes.
  - Newly added strict-dirty `.ts` file (e.g. implicit `any`, `null` dereference) fails.
  - Modified legacy file with strict errors is not falsely flagged.
  - Unreachable `--base` ref fails closed.
- Update `tldw_Server_API/tests/CI/test_frontend_required_workflow.py` to pin the new `Run strict TypeScript ratchet on new frontend files` step.
- Run: `node scripts/check-shared-hooks.mjs`, `bun run lint` (via `node ./node_modules/eslint/bin/eslint.js .`), `tsc --project tsconfig.strict.json`, `vitest` on both script test suites, and Python CI workflow contract tests (`test_frontend_required_workflow.py`, `test_license_first_workflow_contracts.py`, `test_release_workflow_contracts.py`).
