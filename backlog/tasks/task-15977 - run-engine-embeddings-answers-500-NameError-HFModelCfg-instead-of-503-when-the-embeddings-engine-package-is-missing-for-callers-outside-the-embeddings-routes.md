---
id: TASK-15977
title: 'run_engine_embeddings answers 500 (NameError: HFModelCfg) instead of 503 when
  the embeddings engine package is missing, for callers outside the /embeddings routes'
status: To Do
labels:
- architecture-review
- follow-up
- backend
- embeddings
dependencies:
- TASK-13950.224
references:
- TASK-13950.224
- .superpowers/sdd/2026-11-30-task-13950-28-followups/task-D-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the PR D review (#3947, minor 2). When EMBEDDINGS_AVAILABLE is false, run_engine_embeddings in core/Embeddings/engine_execution.py raises NameError (HFModelCfg and the other config classes are undefined), which is not in the noncritical tuple. Callers of create_embeddings_batch_async other than the /embeddings routes (collections, media embeddings, workers, A/B recipe runs) get a 500 or a job crash. Only the /embeddings routes check availability. Pre-existing; TASK-13950.224 made it reachable instead of failing at import.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 run_engine_embeddings raises HTTPException 503 when EMBEDDINGS_AVAILABLE is false, with a test that blocks the engine import and calls it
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
