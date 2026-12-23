---
id: TASK-16161
title: Capture a reviewed Studio output as a prompt-family regression case
status: Done
labels:
- prompt-studio
- chatbook
- regression
dependencies:
- TASK-16159
references:
- https://github.com/shirkattack/PromptCraft/blob/f828959016d1b07ba4ffec66725433ae8256c37b/API/app/api/v1/endpoints/sessions.py
- tldw_Server_API/app/api/v1/schemas/prompt_studio_test.py
- tldw_Server_API/app/core/DB_Management/prompt_studio_db/repositories/prompt_versions.py
- Docs/ADR/055-prompt-studio-db-single-implementation.md
- Docs/Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md
- Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md
- Docs/ADR/153-prompt-studio-reviewed-case-provenance.md
- https://github.com/rmusser01/tldw_server/pull/4454
- https://github.com/rmusser01/tldw_chatbook/pull/4059
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Turn a specific bad Studio answer into a reusable case for later saved revisions of the same Chatbook prompt. Capture the failed version and input, then let the reviewer define the expected behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 From a comparison result the reviewer can edit the input, describe the failure and supply a checkable expectation before confirming save. Cancellation leaves the project untouched.
- [x] #2 The saved Studio case retains its source prompt version and a stable relationship to the prompt family. Later revisions can find and run it even when instructions change.
- [x] #3 The rejected answer is distinguishable from the expected answer. A note without a machine-checkable expectation is visibly marked for human review and is excluded from automatic pass rates.
- [x] #4 The case stays scoped to its owning project. Retrying the same save does not duplicate it. Tests cover capture, a later revision, project isolation and retry.
- [x] #5 A renamed descendant can discover and rerun a saved case after hard deletion of the root or an intermediate. Case access remains project scoped.
- [x] #6 POST /test-cases/run and authorized run history agree on exact pass (1), exact miss (0) and human review (null), with one provider call and one run row per successful inference.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Extend the comparison's editable case draft. Store the source prompt version in the owning project and identify family membership using the source version’s immutable family_uuid. The current test-case create contract accepts project_id and optional signature_id. Prompt names can change or match other prompts. Retain the reviewer note separately from the checkable expectation. For meeting notes with no assigned owner, a reviewer could supply the expected response “Unassigned”. ADR required: yes for durable case provenance. ADR-055 governs the Studio repository.
Design and implementation plan drafted on 2026-12-10. Stage 2 specifies reviewed evidence, atomic save replay, family lookup and rerun. ADR required: yes. Proposed ADR-153 records the project-scoped persistence contract. Implementation is pending.
Stage 2 reads the inherited family_uuid from the source version. Route reviewed HTTP batch and optimizer single-case execution through one grade-and-persist path. Add the Unassigned, Sam and manual-case endpoint/history tests. ADR required: yes. Proposed Docs/ADR/153-prompt-studio-reviewed-case-provenance.md covers family identity and reviewed outcomes.
Verified one capture under lost-response replay and quota, family lookup after hard deletion, and exact and manual reruns through the HTTP entry. Public synchronous/background evaluation, history and optimizer aggregation preserve manual-only null grades.
Server 7ad81426a0; Chatbook a9a6f5d27e and 494f8894b8. Verification is recorded in Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md. The scoped server and client scans introduced no new Ruff or Bandit findings. The broader Library fixture and runtime audit also fail on the original client branch. The 74 focused client tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed cases preserve the original input and observed answer separately from the editable test input and expectation. A renamed surviving version can find and rerun its family cases after a hard deletion. Exact matches and misses persist as 1 and 0, and human review persists a null grade.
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
