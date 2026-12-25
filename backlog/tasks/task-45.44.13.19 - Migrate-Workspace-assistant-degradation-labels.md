---
id: TASK-45.44.13.19
title: Migrate Workspace assistant degradation labels
status: Done
labels:
- design-system
- frontend
- research-workspace
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear the two hardcoded product-state fallbacks in the Research Workspace default assistant dialog under GitHub #1670. Use the state registry for Permission denied and Unavailable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the canonical permission-denied and unavailable labels as fallbacks for the existing translation keys.
- [x] #2 Cover permission denial and the generic unavailable case in the rendered default assistant dialog, including its persona redaction.
- [x] #3 Verify the two findings clear and the patch remains independent of the open WorkspaceHeader work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is needed. This adopts the existing state registry for two localized fallback labels in the Workspace default assistant dialog.
Verified on remote dev 75cdce7a29. Both new rendered assertions failed on the original literals. All 138 focused WorkspaceHeader, state registry, and verifier tests passed after the change. Shared UI typecheck, scoped ESLint, and whitespace checks passed. Bandit found zero Python files in the touched TypeScript scope. Independent code review returned no findings.
The exact verifier inventory removed only the Permission denied and Unavailable findings from WorkspaceHeader. Blocked findings went from 26 to 24 for #1670 and from 97 to 95 globally. The full verifier reports 95 blocked findings and 28 stale entries.
The source hunk merged cleanly in local three-way comparisons against open PRs #3020, #3480, #3509, and #3642. The regression hunk merged cleanly against #3480 and #3509, the two PRs touching WorkspaceHeader tests.
Rendered default assistant tests verify both fallback paths and persona-name redaction. A direct registry check confirms both English fallback strings match the original copy. This label-source-only change keeps the existing dialog layout.
Tracked in [PR #3698](https://github.com/rmusser01/tldw_server/pull/3698).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Research Workspace uses design-system fallbacks for Permission denied and Unavailable in its default assistant dialog. The two existing translation keys take priority.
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
