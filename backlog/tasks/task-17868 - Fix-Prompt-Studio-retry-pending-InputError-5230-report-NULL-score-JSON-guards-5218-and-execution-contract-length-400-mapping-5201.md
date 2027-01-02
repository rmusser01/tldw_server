---
id: TASK-17868
title: Fix Prompt Studio retry-pending InputError (#5230), report NULL score/JSON
  guards (#5218), and execution contract length/400 mapping (#5201)
status: Done
labels:
- bug
- prompt-studio
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retroactive review follow-up remediating Critical and Important defects in Prompt Studio (#5230, #5218, #5201). ADR required: no (bugfixes within existing Prompt Studio DB and execution contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Support clear_started_at/clear_completed_at in OptimizationsRepository.update and PromptStudioDatabase.update_optimization and use them in jobs_worker._mark_retry_pending_safely (#5230 C1)
- [x] #2 Avoid running before_completion on terminal completed/failed rows in optimization_engine.py (#5230 I2)
- [x] #3 Do not fabricate overall_score=0 on NULL/empty aggregate_metrics and guard _stored_json/test_run_ids against malformed JSON/non-ints in evaluation_reports.py (#5218)
- [x] #4 Map prompt_length_limit to HTTP 400 in prompt_studio_test_cases.py, map all local StructuredPromptAssemblyError codes to HTTP 400 in prompt_studio_prompts.py, and bound pre-render length in non-strict assemble_prompt_definition (#5201)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed Prompt Studio retry-pending InputError via clear_started_at/clear_completed_at (#5230 C1), skipped before_completion on terminal completed/failed rows (#5230 I2), stopped fabricating overall_score=0 on NULL aggregate_metrics and guarded _stored_json/test_run_ids (#5218), and mapped prompt_length_limit and local assembly errors to HTTP 400 with pre-render max_total_length enforcement (#5201). Verified 156 tests passed + 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
