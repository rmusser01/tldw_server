---
id: TASK-16426
title: Verify hosted admin checkout, subscription changes and revenue in a sandbox
  tenant
status: To Do
labels:
- admin-ui
- verification
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Standalone admin audit TASK-16073 (DOC-15). Use the hosted test tenant with billing enabled and payment processor test mode. Local OSS fixtures cover unavailable states.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Compare onboarding prices to the test catalog and finish sandbox checkout. Verify the tenant and plan after reload.
- [ ] #2 Change the subscription and reconcile a paid test invoice, currency and revenue analytics against the sandbox ledger. Record sanitized evidence and clean up test data.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
