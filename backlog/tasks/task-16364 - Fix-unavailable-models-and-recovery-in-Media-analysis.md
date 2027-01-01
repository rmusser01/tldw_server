---
id: TASK-16364
title: Fix unavailable models and recovery in Media analysis
status: In Progress
created_date: 2026-11-17 05:03
references:
- https://github.com/rmusser01/tldw_server/pull/3491
updated_date: 2026-11-17 05:55
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use verified Ollama model inventory and suppress unavailable MLX runtime. Require a fresh catalog selection and give safe recovery guidance when Media analysis fails.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Unavailable bundled Ollama and MLX models are excluded, while working models remain selectable.
- [x] #2 The dialog waits for catalog verification and displays safe recovery guidance.
- [x] #3 Backend and frontend regressions cover both behaviors.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Reuse provider discovery, readiness, and chat error formatting. ADR-025 governs provider routing. No new ADR.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
87 backend readiness and catalog tests, 100 model service tests and 33 AnalysisModal tests passed. Bandit found no issues in the edited backend files. The 402 regression verifies an explicit workspace monthly token limit message when the response names that category, with no fallback generation retry.
Renumbered from TASK-15554 during the #3491 rebase because dev already uses that ID for Quick Ingest. ADR-084 requires a unique task ID.
Rebased #3491 on 52085ad056. Preserved server-side source hashing, interrupted stream checks, size limits and cancellation. A regression first failed on a raw provider exception logged after reopening the dialog. Used a fixed warning and verified the stale catalog stays unavailable. Tested stream refusal on the first read. All 230 backend and 226 UI tests passed without skips. ESLint reported no errors and 15 existing explicit-any warnings. Ruff had three existing findings and Bandit found no new production issues. ADR-025 still applies. No live model or browser tests were run. Awaiting hosted CI.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The picker uses discovered Ollama models, excludes missing MLX runtimes and requires a fresh catalog before generation. The dialog gives recovery guidance without logging the discovery exception and avoids a second generation request on usage refusals.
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
