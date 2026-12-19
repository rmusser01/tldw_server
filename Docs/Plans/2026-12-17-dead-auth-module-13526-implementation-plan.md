# Implementation Plan: Delete the dead WebUI auth module (TASK-13526)

Branch: `codex/13526-dead-auth-module` (stacked on `codex/13526-url-predicates`, PR #5850)
ADR check: **ADR required: no.** Removal of a module with no production importer; sets no rule.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- `apps/tldw-frontend/lib/auth.ts` (290 lines) exports `getAuthMode`, `authService` and four
  types. Its only importers are three test files: `__tests__/auth.mode.test.ts`,
  `__tests__/auth.logout.test.ts` and `lib/__tests__/auth.login.test.ts` (366 lines together).
  No production module imports it, under any path spelling.
- The live path is `TldwAuth` (`packages/ui/src/services/tldw/TldwAuth.ts`), reached from
  `routes/login.tsx`, `pages/_app.tsx` and `lib/configured-auth-state.ts`.
- Item 6 of the task called the two "both actively patched". That was true until 2026-08-22,
  when the TASK-12115 hardening commits touched both; the dead module's last change is a
  sweeping commit on 2026-10-04. Since then nothing has needed it.
- What its suites cover, against the live path:
  - Logout ordering and the recovery-key cleanup are covered for the live service by
    `tldw-auth.logout.test.ts` ("clears Task 14 records after tokens and before the logout
    boundary", "dispatches one logout boundary after hosted credentials are cleared").
  - `getAuthMode` has no live counterpart; `_app.tsx` derives auth state from
    `getConfiguredAuthState`.
  - Login error mapping differs by design. The live `mapMultiUserLoginErrorMessage` handles
    lockout, invalid credentials, forbidden and unreachable; MFA goes through the login page's
    own prompt. It has no special message for rate limiting or 5xx. The dead module had one for
    each, so those cases cannot be ported without inventing live behavior. Recorded, not changed.

## Stage 1 — Delete
**Goal**: Remove the module and its three suites.
**Success Criteria**: nothing else changes; both typechecks pass, which proves no importer existed;
  the six static gates pass.
**Tests**: no new test. A file's absence needs none, and an import of a missing module fails the
typecheck.
**Status**: Complete. Four files, 656 lines deleted. Both typechecks pass with no other change, which is
the proof that no importer existed. All six static gates pass; import ratchet 6,817 files, 4 cycles
against 4 baselined, boundaries 0 violations; shared-UI lint 0 failures; WebUI lint 0 errors, 198
warnings, unchanged.

## Out of scope
- Adding rate-limit and 5xx messages to the live login page: a behavior decision.
- The WebUI's locally implemented UI primitives, the other half of item 6: a decision, recorded on
  the task.
