# ADR-325: Frontend React Hooks, `no-explicit-any`, monolith auto-shrink, and new-file strict TypeScript ratchets

**Status:** Proposed
**Date:** 2026-12-13
**Backfilled from:** not backfilled
**Decision owner:** Repository maintainer
**Related task:** TASK-16445
**Related spec/plan:** `Docs/superpowers/specs/2026-12-13-frontend-hooks-strict-ts-monolith-ratchets-design.md`, `Docs/superpowers/plans/2026-12-13-frontend-hooks-strict-ts-monolith-ratchets.md`

## Decision

Enforce four additional frontend static guardrails on every `frontend-required` PR:
1. Promote `react-hooks/set-state-in-effect`, `react-hooks/immutability`, `react-hooks/refs`, and `@typescript-eslint/no-explicit-any` to `"error"` with pre-existing violations frozen in `apps/tldw-frontend/eslint-suppressions.packages-ui.json` and `-- <reason>` required on inline disables.
2. Enforce tight auto-shrink code-line ceilings on `frozenUiFiles` monoliths inside `apps/tldw-frontend/scripts/check-shared-hooks.mjs` so freed lines cannot be silently refilled.
3. Enforce `strict: true` TypeScript (`0` errors) on all newly added frontend `.ts`/`.tsx` files under `apps/packages/ui/src/` and `apps/tldw-frontend/pages/` via `apps/tldw-frontend/scripts/check-strict-ts-ratchet.mjs`, alongside expanding `apps/tldw-frontend/tsconfig.strict.json`.

## Context

`apps/tldw-frontend/eslint.config.mjs` previously left `react-hooks/set-state-in-effect`, `react-hooks/immutability`, and `react-hooks/refs` disabled and `@typescript-eslint/no-explicit-any` as a non-blocking warning. Meanwhile, `frozenUiFiles` only prevented growth above a static cap (allowing freed lines to remain as unguarded headroom), and both `apps/tldw-frontend/tsconfig.json` and `apps/packages/ui/tsconfig.json` ran with `"strict": false`, allowing new frontend modules to introduce untyped or null-unsafe code without compiler pushback.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Flip `"strict": true` globally in `tsconfig.json` immediately | Breaks hundreds of legacy frontend files in one massive unreviewable PR. |
| Fix all existing `set-state-in-effect` / `no-explicit-any` violations before turning on ESLint errors | Delays stopping new regressions indefinitely while legacy cleanup drags on. |
| Keep rules as ESLint warnings | Warnings do not fail CI and are routinely ignored by both humans and coding agents. |

## Consequences

- Existing violations of the 4 newly promoted ESLint rules are frozen at exact per-file counts in `eslint-suppressions.packages-ui.json`; new violations fail `frontend-required`, and fixes must prune stale suppressions.
- Shrinking a frozen chat monolith requires lowering its ceiling in `eslint.config.mjs`, locking in progress permanently.
- Every newly created frontend `.ts`/`.tsx` source file under `packages/ui/src/` or `tldw-frontend/pages/` must compile under TypeScript `strict: true` with 0 errors.
- Existing clean hook rules (`purity`, `static-components`, `use-memo`) remain unfreezable with zero tolerance.

## Follow-up

- Continue burning down entries in `eslint-suppressions.packages-ui.json` and promoting legacy modules into `tsconfig.strict.json`.
