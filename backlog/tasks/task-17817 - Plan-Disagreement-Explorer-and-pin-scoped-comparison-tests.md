---
id: TASK-17817
title: Plan Disagreement Explorer and pin scoped comparison tests
status: Done
labels:
- research-workspace
- studio
- tests
dependencies:
- TASK-17816
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Start Phase 3 of TASK-16534 with a code-backed reuse review, private comparison design, implementation plan and tests for D1 through D6.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Document verified module boundaries, selection and contradiction safety.
- [x] #2 Plan phased owner-only comparison work under a proposed structured draft decision.
- [x] #3 Provide runnable tests for current seams and pinned Phase 3 behavior, with a 30-pair evaluation set.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check. ADR required: yes before durable writes. ADR-359 governs ledger authority. ADRs 145, 165 and 166 constrain Studio history. This task proposes a separate private draft boundary without enabling writes.
Plan in Docs/superpowers/plans/2026-12-17-disagreement-explorer.md. Design in Docs/Design/research-workspace-structured-drafts.md. ADR check. ADR required: yes for durable comparison versions. ADR path: Docs/ADR/360-workspace-private-comparison-drafts.md (proposed). Keep ADR-359 unchanged.
Reviewed the real verification report path, Research contradiction markers, FVA retrieval and adjudication, Media cluster permissions, ledger evidence and recheck lifecycle, Sync and Studio. Existing checks prove that identical passages can appear contested without a model and that multiple selected sources must be narrowed per attribution. Proposed ADR-360 is pending owner decision. Confirm the ADR index on integration because a separate extension branch also used number 348.
Tests first. Initial run 11 passed and 6 missing scorer failures. New tests 17 passed. Combined backend run 207 passed and 2 subtests passed, with no skips. Confirmed 11 separate Stage 1 examples intentionally fail in a temporary file on the two future module imports. The 30-pair corpus is synthetic and its checksum is pinned. No real model evaluation or browser feature run. Ruff, compileall, 47 document links, ADR status and Bandit passed. Bandit excluded assertion B101 only for pytest.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Documented existing behavior and D1-D6 implementation steps, proposed private workspace drafts, and supplied executable reuse tests and a blinded evaluation helper. The next reviewable change is selection and conservative comparison rules in memory. No persistence, API or runtime behavior changed.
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
