---
id: TASK-45.44.8.8
title: Use canonical Prompt Studio availability labels
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear eight canonical Unavailable findings in Prompt Studio under https://github.com/rmusser01/tldw_server/issues/1665. Reuse the shared registry fallback in the evaluation table, evaluation details, and optimization Best Score. Preserve localization, neutral presentation, saved provenance, and real zeros. No baseline or guard edits.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared unavailable fallback for all eight evaluation and optimization labels.
- [x] #2 Preserve localized labels and the distinction between absent data and recorded zero.
- [x] #3 Verify the eight findings are cleared without changing the baseline or guard.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced all eight literal availability fallbacks with the registry label via common:unavailable. The evaluation tests distinguish missing counts, metrics and model provenance from recorded zero; optimization tests confirm translated text wins and only real scores get percent formatting. All 94 focused tests passed across six suites. Five changed TSX files type-check with no new ESLint findings. The guard clears exactly eight blockers and leaves the baseline unchanged. Together with pending PR #4517 this covers all sixteen current Prompt Studio blockers. Bandit not applicable: no Python code changed.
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
