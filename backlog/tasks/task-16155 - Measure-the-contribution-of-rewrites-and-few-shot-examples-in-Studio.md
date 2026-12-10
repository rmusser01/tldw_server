---
id: TASK-16155
title: Measure the contribution of rewrites and few-shot examples in Studio
status: To Do
labels:
- prompt-studio
- evaluation
- follow-up
dependencies:
- TASK-16152
- TASK-16153
- TASK-16154
references:
- https://github.com/shirkattack/PromptCraft/blob/f828959016d1b07ba4ffec66725433ae8256c37b/Web/components/eval-results-card.tsx
- https://github.com/shirkattack/PromptCraft/blob/f828959016d1b07ba4ffec66725433ae8256c37b/API/app/services/embedding_service.py
- tldw_Server_API/app/core/Prompt_Management/prompt_studio/optimization_engine.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up after the first three features ship. Show whether instructions, examples or their combination explain a result by running four labeled variants against one recorded set of held-out cases.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Compare the original, rewrite, original with selected examples, and rewrite with the same selected examples using identical held-out inputs, metric and model settings.
- [ ] #2 Examples come only from the recorded training partition. The report identifies the selected examples and shows scores, case counts, gains, regressions and failures for each variant.
- [ ] #3 A tie or a loss preserves the original recommendation. The user can inspect each variant and its actual outputs before choosing one.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Schedule after the first three tasks. Reuse their comparison output, reviewed cases and held-out split. Use identical selected demonstrations for both variants that include examples. ADR required: no additional ADR anticipated while this uses the same execution, provenance and scoring contracts.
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
