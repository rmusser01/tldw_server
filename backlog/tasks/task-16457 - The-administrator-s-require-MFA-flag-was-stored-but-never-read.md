---
id: TASK-16457
title: The administrator's require-MFA flag was stored but never read
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15901
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
POST /api/v1/admin/users/{id}/mfa/require stored users.metadata.require_mfa and nothing read it, so a flagged account kept signing in with a password alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A flagged account without MFA gets the 202 challenge with an enrolment object at password and SSO sign-in, and cannot get a session until it enrols
- [x] #2 A lost enrolment race answers 400, not 500
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Built in PR B of the AuthNZ MFA/SSO burn-down: commits 32f6cbfc86, aa04428730, cf1774cd3d (the only-if-unset guard bound as a parameter) and c1c4928c63 (MFAAlreadySetError crosses the pool's transaction as a 400). The WebUI and admin UI enrolment is PR C's.
Bandit is not installed in the venv; ruff --select S on the changed app files found nothing new against dev.
Renumbered from TASK-16455 before the first push: open PR #5483 took that id.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
users.metadata.require_mfa is read at password, emailed-link and SSO sign-in. A flagged account without MFA gets the 202 challenge with an enrolment object and enrols inside it (a conditional write; a lost race answers 400). An emailed link answers 401 mfa_enrollment_required, and turning MFA off answers 403 mfa_required_by_admin. Commits 32f6cbfc86, aa04428730, cf1774cd3d, c1c4928c63. Tests: test_mfa_sign_in_sqlite.py and test_mfa_sign_in_postgres.py, plus the SSO enrolment test in test_oidc_login_flow.py.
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
