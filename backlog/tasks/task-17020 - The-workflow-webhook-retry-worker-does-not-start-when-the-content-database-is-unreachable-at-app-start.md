---
id: TASK-17020
title: The workflow webhook retry worker does not start when the content database
  is unreachable at app start
status: To Do
labels:
- workflows
- postgres
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
run_workflows_webhook_dlq_worker (tldw_Server_API/app/services/workflows_webhook_dlq_service.py:305-306) opens the content backend and the workflows database outside any try, before its loop. If the content database is unreachable when the app starts, the worker task ends with the error and no webhook retry is sent until the next restart. Found while planning TASK-15902 part 1 (PR E).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The worker survives an unreachable content database at app start and begins retrying once it is reachable, and a test pins it
- [ ] #2 A failed start is logged at warning, not lost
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
