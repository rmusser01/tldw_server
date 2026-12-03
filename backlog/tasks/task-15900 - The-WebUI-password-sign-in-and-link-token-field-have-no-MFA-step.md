---
id: TASK-15900
title: The WebUI password sign-in and link-token field have no MFA step
status: To Do
labels:
- authnz
- webui
dependencies:
- TASK-15680
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TldwAuth.login hands a 202 MFA challenge to publishLogin as a sign-in with no token, so an account with MFA on cannot sign in with a password in the WebUI (routes/login.tsx, Settings/tldw.tsx, Onboarding/validation.ts). The Settings "Magic link token" field and onboarding call verifyMagicLink without a code, and the lock mail's token box leads there, so the mail tells an account with two-factor authentication to open the link instead. Password sign-in treats a failed MFA status lookup as MFA off (auth.py login), while emailed links answer 503. Found while building TASK-15680, which made the emailed-link page ask for the code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Password sign-in in the WebUI asks for the code after a 202 challenge and completes it through /auth/mfa/login
- [ ] #2 The Settings Magic link token field and onboarding ask for the code after 401 mfa_required, and the lock mail no longer needs to send an account with two-factor authentication away from the token field
- [ ] #3 Password sign-in treats a failed MFA status lookup as emailed links do (503), not as MFA off
- [ ] #4 The WebUI can turn two-factor authentication on (it asks for the current password) and off, or the user guide says where that is done
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-11-30 with the TASK-15680 pull request (the account-lock burn-down, server and security). ADR 104, "MFA on emailed links (TASK-15680)" and Known limits.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
