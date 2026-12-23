---
id: TASK-16958
title: Evaluation recipe judges never use the server's provider key
status: To Do
labels:
- evaluations
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the TASK-16535.30 whole-branch review (#5842). The summarization-quality and RAG-answer-quality recipe judges call run_geval with api_key=judge_config.get('api_key') (recipe_runs_jobs_worker.py _score_summary_with_geval; recipes/rag_answer_quality_execution.py _build_reference_comparison). Nothing in the app sets judge_config.api_key, so unless a request sends one, ms_g_eval.validate_inputs refuses for a missing key and the judge never scores. The workflow G-Eval step had the same bug; TASK-16535.30 fixed it by passing resolve_provider_api_key_from_config(api_name). Also since TASK-16535.30, that refusal is a ChatConfigurationError(error_code='missing_provider_credentials'), a ChatAPIError these callers catch, so a sample now reads 'Summary judge unavailable.' or 'Reference judge unavailable.' where it used to carry the ValueError's 'API key is required for <provider>' text.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With no api_key in judge_config, both recipe judges resolve the server key for the judge provider, as the workflow G-Eval step does; a test pins each
- [ ] #2 With no key anywhere, a sample's judgment says the judge provider's key is missing, not only '<kind> judge unavailable.'; a test pins it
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
