---
id: TASK-16032
title: Fix the ADR-029 Backlog task reference
status: Done
labels:
- docs
- adr
references:
- https://github.com/rmusser01/tldw_server/pull/4389
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Correct the static PyPI WebUI proposal and September reconciliation to cite the renumbered planning task, TASK-15075.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Correct both canonical references and their published mirrors.
- [x] #2 Verify the target against the renumbering record and preserve the proposed decision.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This corrects metadata on existing proposed ADR-029 and its reconciliation, with no architecture change. Keep PR #4386 armed and do this on a separate branch.
Confirmed the TASK-12158 to TASK-15075 mapping in Docs/Development/Backlog_Task_Id_Renumbering.md and matched TASK-15075 frontmatter and title. The two source documents differ only by the ID substitution, and the generated mirrors match byte for byte. The tracked-file publishing manifest test passed (1 test, 8 warnings). Full-tree regeneration still differs only at the existing PostgreSQL migration-guide mirror. Bandit inapplicable to Markdown-only changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Corrected the planning task reference in ADR-029, the September reconciliation, and their published copies. The proposal remains Proposed.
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
