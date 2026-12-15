---
id: TASK-16140
title: Delete the embeddings orchestrator's unreachable generic adapter branch
status: To Do
labels:
- embeddings
dependencies:
- TASK-13950.228
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After TASK-13950.228 (PR B) POST /embeddings never passes execution_path=adapter, so the coordinator's adapter attempt (core/Embeddings/execution_coordinator.py:35-108), orchestrator.create_adapter and the preparation/workflow execution_path field are unreachable; the executor's create_adapter is already gone. About 55 test references (Embeddings_isolated: test_execution_coordinator, test_embedding_orchestrator, test_workflow_*, test_preparation_pipeline). Delete the branch and those tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The orchestrator's generic adapter branch (execution_path and the adapter attempt that now always returns None) is deleted, and a test shows POST /embeddings behaves as before for every implemented provider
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
