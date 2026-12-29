---
id: TASK-16429
title: Verify admin provider validation with a live sandbox provider
status: To Do
labels:
- admin-ui
- verification
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Standalone admin audit TASK-16073 (DOC-15). Requires an operator-configured provider sandbox in a test tenant. Use only approved non-production connections.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Run the UI validation workflow against the configured sandbox and compare the result to the provider’s recorded request outcome.
- [ ] #2 Record the deployed build, provider type and sanitized result after reload. Remove temporary test settings and exclude all secrets.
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
