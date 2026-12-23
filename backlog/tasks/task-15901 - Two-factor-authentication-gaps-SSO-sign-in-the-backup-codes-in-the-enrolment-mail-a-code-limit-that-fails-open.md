---
id: TASK-15901
title: 'Two-factor authentication gaps: SSO sign-in, the backup codes in the enrolment
  mail, a code limit that fails open'
status: To Do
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
- [ ] #1 An SSO sign-in to an account with MFA on asks for the code before tokens are issued, or ADR 104 records why it does not (the identity provider's own second factor)
- [x] #2 The owner decides whether the enrolment mail keeps carrying the backup codes (recommended: it becomes a notice, the enrolling client already gets the codes in the answer); the code and ADR 104 Known limits follow the decision
- [ ] #3 The reservation of the two MFA code checks fails closed when the Resource Governor is off or its policy is missing, or ADR 104 records why it stays as it is
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-11-30 with the TASK-15680 pull request. ADR 104, "MFA on emailed links (TASK-15680)" and Known limits.
Criterion 2 (2026-12-03): the owner decided the enrolment mail becomes a notice without the backup codes. Built in the first pull request of the second account-lock burn-down: EmailService.send_mfa_enabled_email has no backup_codes parameter and the mfa_enabled template lists none; the codes stay in the responses of POST /auth/mfa/setup and POST /auth/mfa/verify. Test: tests/AuthNZ/unit/test_email_service.py::TestTemplateEmailSending::test_mfa_enabled_mail_carries_no_backup_codes. A mail sent before the change still lists codes (Known limits, ADR 104). Criteria 1 and 3 stay open.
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
