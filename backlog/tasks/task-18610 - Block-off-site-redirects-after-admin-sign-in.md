---
id: TASK-18610
title: Block off-site redirects after admin sign-in
status: Done
created_date: 2026-12-29 17:44
labels:
- admin-ui
- security
priority: high
modified_files:
- admin-ui/lib/auth-navigation.ts
- admin-ui/lib/auth-navigation.test.ts
updated_date: 2026-12-29 17:58
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
sanitizeRedirectPath in admin-ui/lib/auth-navigation.ts rejects //host but accepts /\evil.com, which browsers resolve to http://evil.com/. The login page passes the result to window.location.assign, so a crafted /login?redirectTo= link sends an admin to another site after a successful sign-in.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A redirectTo value that a browser would resolve to another origin falls back to the default page, including backslash forms
- [x] #2 A redirectTo value whose resolved path starts with // falls back to the default page
- [x] #3 Ordinary admin paths, including query strings and fragments, are still honoured unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add failing tests to lib/auth-navigation.test.ts. 2. In sanitizeRedirectPath, resolve the value against a fixed placeholder origin and require the same origin and a path not starting with //. 3. Run the admin-ui suite, lint, typecheck and a browser sign-in check.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Input-validation bug fix inside one existing helper; no boundary, storage or auth-contract change.
Verification: 8 of the new unsafe cases failed before the fix; the placeholder-host test fails when the raw value is returned. Admin UI suite 1137 passed; the last test was added afterwards and passes in the focused run (25). Lint 0 errors, typecheck 0 errors.
Live check: Next dev server, stub backend, Chromium password sign-in. /login?redirectTo=/\evil.example landed on evil.example before the fix and on / after it; /users?tab=keys&next=//x was honoured both times.
Skips: Bandit (no Python changed); no docs describe this helper; real-backend Playwright suites not run locally. run_local_ci.py --fast passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
sanitizeRedirectPath now resolves the value the way a browser does, requires the same origin and a path not starting with //, and returns the checked path instead of the raw text.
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
