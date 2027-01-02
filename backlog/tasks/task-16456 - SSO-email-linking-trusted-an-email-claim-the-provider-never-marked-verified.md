---
id: TASK-16456
title: SSO email linking trusted an email claim the provider never marked verified
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15901
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The SSO callback linked a sign-in to the local account with the same email, or created an account, on the strength of an email claim the identity provider had not marked verified, so a provider that lets a user set an unverified address could take over a local account.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The callback links by email or creates an account only when the mapped email_verified is true
- [x] #2 A provider that sends no verified claim can be trusted explicitly with assume_email_verified, read strictly
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found by the TASK-15901 investigation. Built in PR B of the AuthNZ MFA/SSO burn-down: commit 3ff52faed4 (the email rule) and fed57a08a4 (the strict assume_email_verified read, and a remapped email no longer inherits the default verified claim). ADR 104 and the CHANGELOG carry the upgrade note.
Bandit is not installed in the venv; ruff --select S on the changed app files found nothing new against dev.
Renumbered from TASK-16454 before the first push: open PR #5483 took TASK-16455, so the three new ids moved above it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The SSO callback, resolve_user_for_login and the dry run link or create an account by email only when the mapped email_verified claim is true (403 otherwise; dry-run action deny_unverified_email). assume_email_verified is read strictly (is True), and a remapped email is not vouched for by the default email_verified claim. Commits 3ff52faed4, fed57a08a4. Tests: tests/AuthNZ_Federation (89 passed) and test_provisioning_service.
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
