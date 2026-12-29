---
id: TASK-16534
title: Test remote logout failure with verified and unverified speech owners
status: Done
labels:
- tests
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared UI logout test still expects the simple unconfirmed result when it cannot verify which durable speech preferences were cleared. Exercise both outcomes without changing the sign-out service.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify remote failure reports unconfirmed for a verified owner after speech cleanup.
- [x] #2 Verify an unverified owner reports both incomplete speech cleanup and unconfirmed remote logout.
- [x] #3 Both outcomes clear the tokens before one logout boundary and keep existing failure logging checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Review of #5851. Reproduced on unchanged dev f34f2c70ebe with 30 passes and the same one failure in the logout and TTS preference suites. Related to TASK-13140.4. No ADR needed because this tests the existing contract.
Verified 80 tests in the live logout, identity, cookie and preference suites. The earlier failure on dev was the sole failure among 31 logout and preference tests. Scoped ESLint passed. No Python changes to scan with Bandit. No runtime, documentation or architecture change. No skipped tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The logout failure test now covers a verified speech owner and a missing owner. It verifies each result, one cleanup with the outgoing scope, token removal and exactly one subsequent logout boundary.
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
