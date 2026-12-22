---
id: TASK-17058
title: Decide how much of a document the position judge sees
status: In Progress
created_date: 2026-12-22 21:31
dependencies:
- TASK-17057
labels:
- research-workspace
- studio
references:
- Docs/superpowers/plans/2026-12-17-disagreement-explorer.md
updated_date: 2026-12-22 23:11
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The verifier shows the judge one 480 character excerpt per document. For the Disagreement Explorer that excerpt must support the finding, its direction and its whole scope. Papers often state population and method far from the result, so most real positions may stay unresolved. This is safe but may leave little to show. Decide before Stage 2 fixes the stored shape.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Choose wider or several excerpts per position, or scope checked with its own passages, and record why.
- [x] #2 A document that states scope and result far apart can produce a supported position.
- [x] #3 Flashcard and table verification keep their current excerpts unless changed on purpose.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
The owner chose separate passages on 2026-12-22. Extraction returns a value and a quote for each scope dimension. The finding is checked first. For supported findings, each stated dimension is checked against its own excerpt together with the finding's excerpt, so a detail from another study in the same document cannot be borrowed. Only confirmed values stay in scope, and each keeps its passages. ADR required: no, ADR-349 already covers field-level references.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tests first on the real engine with only model replies faked. 128 tests pass in the two Explorer files. Flashcard and table verification are unchanged. Remaining limit: scope must be stated in the same 24,000 character window as its finding. No real model was called.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Each scope detail is confirmed by its own passage, judged beside the finding it belongs to. Unconfirmed details are unknown.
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
