---
id: TASK-17774
title: Reopen a workspace cached under an older scope key
status: To Do
labels:
- frontend
- research-workspace
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
installServerWorkspace refuses to reopen a workspace that the browser cached under an older scopeKey, for example after the server address or account key format changed. Found during TASK-12020.45, which binds commands to the scope key but leaves this behaviour alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Opening a workspace cached under an older scopeKey for the same verified server and account loads the server copy
- [ ] #2 A cached workspace of another account or server is still refused and shows no data
- [ ] #3 Unsaved local changes in the old cache entry are not lost silently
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
