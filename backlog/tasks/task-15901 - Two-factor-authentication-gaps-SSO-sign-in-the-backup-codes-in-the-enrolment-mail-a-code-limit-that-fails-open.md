---
id: TASK-15901
title: 'Two-factor authentication gaps: SSO sign-in, the backup codes in the enrolment
  mail, a code limit that fails open'
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15680
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three gaps the reviews of TASK-15680 left. The SSO callback issues tokens with no MFA step for an account with MFA on. The "Two-Factor Authentication Enabled" mail carries the backup codes and the code step of an emailed link accepts a backup code, so whoever holds the mailbox and still finds that mail holds both factors of an emailed link. The rate limit of the two MFA code checks (/auth/mfa/login and the code step of an emailed link) answers allowed when the Resource Governor is off, its policy is missing or its reservation fails, and each process counts on its own without a shared backend.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An SSO sign-in to an account with MFA on asks for the code before tokens are issued, or ADR 104 records why it does not (the identity provider's own second factor)
- [x] #2 The owner decides whether the enrolment mail keeps carrying the backup codes (recommended: it becomes a notice, the enrolling client already gets the codes in the answer); the code and ADR 104 Known limits follow the decision
- [x] #3 The two MFA code checks (`/auth/mfa/login` and the code step of an emailed link) are limited per account by a database counter of wrong codes that holds whether or not the Resource Governor is on and is shared by every process; the Resource Governor reservation stays as an extra rate limit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-11-30 with the TASK-15680 pull request. ADR 104, "MFA on emailed links (TASK-15680)" and Known limits.
Criterion 2 (2026-12-03): the owner decided the enrolment mail becomes a notice without the backup codes. Built in the first pull request of the second account-lock burn-down: EmailService.send_mfa_enabled_email has no backup_codes parameter and the mfa_enabled template lists none; the codes stay in the responses of POST /auth/mfa/setup and POST /auth/mfa/verify. Test: tests/AuthNZ/unit/test_email_service.py::TestTemplateEmailSending::test_mfa_enabled_mail_carries_no_backup_codes. A mail sent before the change still lists codes (Known limits, ADR 104). Criteria 1 and 3 stay open.
PR B (AuthNZ MFA/SSO burn-down): #2 was already done before this PR (owner decision 2026-12-03; the mail is a notice). #1 ruling: the app's code asks for the second factor at SSO sign-in, not the identity provider's. #3 is the database counter of wrong codes.
Bandit is not installed in the venv; ruff --select S on the changed app files found nothing new against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
SSO sign-in to an account with MFA on now answers the 202 challenge and finishes at /auth/mfa/login; the enrolment mail is a notice; the two MFA code checks are limited per account by a shared database counter that holds without the Resource Governor.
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
