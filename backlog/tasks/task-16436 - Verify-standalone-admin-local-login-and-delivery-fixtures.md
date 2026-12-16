---
id: TASK-16436
title: Verify standalone admin local login and delivery fixtures
status: Done
labels:
- admin-ui
- verification
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Standalone admin audit TASK-16073 (DOC-15). Check locally reproducible login, mail, webhook and provider paths from the original audit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record local functional test evidence for each available fixture and distinguish browser coverage from service coverage.
- [x] #2 Reference the deployment checks for external dependencies and document any remaining gaps.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Admin Chromium against production build and disposable real services: 7 JWT passes including enrolled TOTP, local webhook delivery and provider key persistence. Single-user login, Jobs and provider keys passed. The two-user Kanban case ran under JWT only. A first webhook navigation timeout passed in isolation and again in the seven-test run. Full Vitest 1,121 passed in 174 files with two workers and a 30s timeout after seven 5s timeouts under load. Production build, TypeScript, ESLint, Python fixture Ruff and Bandit passed.
Local Python fixtures: 22 passed across test_mfa_login_sqlite and test_compliance_report_delivery including SMTP handoff and retry. Provider adapter boundary suite 105 passed with controlled doubles. Three incident route tests from PR #4684 at 2b52c10b7c passed against this checkout from a temporary file. Six unchanged controlled-receiver cases passed with reset-before-worker setup. Four fail on the first job claim under plain pytest. TASK-16073.89 records the command and the unresolved default setup. No edits to PR #4684.
Hosted billing TASK-16426, deployed factor policy TASK-16427, relay and callback delivery TASK-16428, provider sandbox TASK-16429, deployment load and memory TASK-16435. See TASK-16073.87 and TASK-16073.88 for local browser and scale evidence. ADR required: no. Exercises existing contracts without changing architecture or CI policy (ADR-106).
Renumbered from TASK-16431 for PR #5073 to avoid a collision with the merge queue.
Review on dev 394d76138b for PR #5073 verified 14 login and MFA UI tests and 12 database, role, export and audit tests. ESLint passed and Ruff and Bandit showed no new findings. Deployed checks remain separate.
TASK-16073.89 follow-up on PR #5073 supersedes the earlier receiver setup caveat. The controlled receiver module now registers the existing recovery matrix fixture. Default pytest passed all six cases, and the four retry/terminal combinations also passed in isolation. PR #4684 remains untouched.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified local enrollment, SMTP submission, callbacks and provider fixtures. TASK-16434 fixed MFA login. TASK-16073.89 made the controlled receiver checks pass under default pytest settings. Five deployment checks remain open in TASK-16426 through TASK-16429 and TASK-16435.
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
