---
id: TASK-15746
title: Reopen the saved Workflow editor graph after reload and support keyboard Save
status: Done
labels:
- webui
- workflows
references:
- TASK-15723.306
- TASK-13260.278.18.83.45
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete TASK-15723.306 using the existing private versioned workflow definitions. Restore the last saved graph for the current owner in the same tab on reload and route Control/Command+S through the normal Save path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Toolbar Save and both platform keyboard shortcuts persist the same named graph. A fresh editor in the same tab restores its nodes, edges, configuration and saved version.
- [x] #2 A previous owner or retired asynchronous load cannot replace the current graph. New/imported drafts do not resume an earlier graph on reload.
- [x] #3 Failed saves retain edits and can be retried. Explicit Open, JSON import/export and private versioned server requests keep their existing contracts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
At dev 0cb8fe10f7 the owner-scoped server Save/Open implementation from eb0c8c9e52 already persisted private definitions. All 108 open PR paths were compared before edits. Only #3269 overlapped and its relevant product code matched dev. Seven regression cases failed on the unmodified dev code. The fix passed 188 shared UI workflow tests, four web route schema tests, and the independent SQLite FastAPI save/run integration test. Scoped TypeScript, ESLint and diff checks passed. Bandit skipped the three TypeScript sources. The component tests use an API fixture with real graph mapping. The backend test uses the real API separately. When tab storage is unavailable the explicit Open action remains available.
Follow-up PR https://github.com/rmusser01/tldw_server/pull/3760 targets dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
In the Workflow editor, Save and Control/Command+S save the current named graph through the private, versioned server API. After a same-tab reload, the verified owner resumes the last saved graph. The tab holds only a definition ID. New and imported drafts, owner changes and later edits keep their intended graph. Failed saves retain edits for retry.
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
