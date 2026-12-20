---
id: TASK-16162
title: Measure the contribution of rewrites and few-shot examples in Studio
status: Done
labels:
- prompt-studio
- evaluation
- follow-up
dependencies:
- TASK-16159
- TASK-16160
- TASK-16161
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
- [x] #1 Compare the original, rewrite, original with selected examples, and rewrite with the same selected examples using identical held-out inputs, metric and model settings.
- [x] #2 Examples come only from the recorded training partition. The report identifies the selected examples and shows scores, case counts, gains, regressions and failures for each variant.
- [x] #3 A tie or a loss preserves the original recommendation. The user can inspect each variant and its actual outputs before choosing one.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Schedule after the first three tasks. Reuse their comparison output, reviewed cases and held-out split. Use identical selected demonstrations for both variants that include examples. ADR required: no additional ADR anticipated while this uses the same execution, provenance and scoring contracts.
2026-12-14 design investigation. Prerequisites landed in rmusser01/tldw_server#4454 and rmusser01/tldw_chatbook#4059. On ca13393d725, 35 existing split, admission, and worker tests passed (6 warnings). The current bootstrap worker, repository checkpoint and report all assume one generated candidate and two sides per case. Four-way scoring must preserve existing bootstrap_holdout_v1 reports, exclude training overlap under both renderings, and avoid recommending from partial evidence. ADR assessment revised after inspecting the code. ADR required: yes for a new four-variant scoring protocol. Docs/ADR/154-prompt-studio-held-out-bootstrap-scoring.md is proposed and covers one candidate only. Keep its v1 semantics and use the backend-neutral repository from Docs/ADR/055-prompt-studio-db-single-implementation.md. Design selection pending before implementation.
2026-12-14. Saved-version design selected. Spec: Docs/Design/2026-12-14-prompt-studio-saved-version-ablation.md. Plan: Docs/superpowers/plans/2026-12-14-prompt-studio-saved-version-ablation.md. ADR required: yes. Proposed Docs/ADR/332-prompt-studio-four-variant-scoring.md preserves the paired protocol while introducing one four-variant Jobs checkpoint, equivalent-input isolation and conservative recommendations. Plan review baseline on Python 3.12.13: 35 existing split, admission and worker tests passed with 2,542 warnings. This work is documentation only. Implementation and acceptance tests remain open.
2026-12-14 review revision. Updated design §1–5 and plan Tasks 1–8 for all eleven findings, including fresh approval per launch, independent experimental names, six-field run provenance, effective settings, size budgets and measured rollout, resolved inputs, two-digest compatibility, output disclosure, durable replay, provider evidence and privacy. Included sample-size labels, observed cost/latency/token coverage and descriptive interaction prose. ADR required: yes. Proposed Docs/ADR/332-prompt-studio-four-variant-scoring.md now owns lifecycle and run identity. Verified document links, snippet syntax, ADR mirror and existing 35-test baseline (2542 warnings). Starting domain implementation.
Stage 1 scoring implemented in ablation_scores.py. All 18 focused tests passed on Python 3.12 with six warnings. Local spec and quality reviews caught swapped control IDs, unbounded reasons, malformed telemetry and a lost stop reason. Reproduced and fixed all four, verified both count invariants, 512 decision inputs and distinct effect sizes. Ruff and Bandit passed (test assertions excluded from Bandit). Preview contract in progress.
Stage 1 complete. Deterministic two-source preview, effective inputs, both training digest formats, explicit approval subject, clipping checks and aggregate scoring implemented. Local spec and quality rechecks passed after fixing native/normalized overlap, role-sensitive clipping, incomplete provenance and asymmetric modules. Existing paired previews return a controlled 422 for incomplete known provenance. 224 focused tests passed (2863 warnings) including SQLite and PostgreSQL freeze/reload. Ruff, Bandit and document checks passed. A synthetic in-memory run covered 1000 groups and 800 outcomes. Database performance, API admission, worker and Chatbook remain open.
Stage 2 request and approval checks. Added strict request/response models, a stable launch fingerprint and verification of both digests. Local review found out-of-range lookup IDs and equivalent numeric settings producing distinct approvals. Fixed and verified both. 85 preview and contract tests passed with 6 warnings. Bandit and Ruff passed on the new contract code. No new endpoint or dispatch enabled.
Stage 2 ancestry lookup and paired integration. Both backends now exclude prior training after renames and example removal. Verified direct and deeper descendants after soft and hard deletion, compact legacy UUIDs and equivalent case aliases. API guide and published copy updated. Local reviews passed after detached-root and UUID fixes. Broader Studio run 1126 passed, 3 skipped, 8798 warnings. Later focused rerun 314 passed, 3 skipped, 4780 warnings. Ruff and Bandit passed. Four-way HTTP admission, durable Jobs, client UX and rollout remain open.
Stage 2 complete locally. Added opt-in preview and create, locked receipts, bounds, redaction and stop handling. Local review fixed receipt leakage, pending reasons after cancellation, project authorization and durable configuration bounds. 72 passed across admission/storage/contracts including SQLite and PostgreSQL. Bandit clean on scope, OpenAPI regenerated. Stage 3 in progress. ADR-332 remains proposed.
Stage 3 implemented and locally reviewed. Kept execution and publication in one commit to ship the worker with its safety checks. Two saved children, strict requests, measured usage, protected history and fenced run evidence now support recovery. Addressed late cancellation, missing state, partial scores, source changes and privacy findings. Studio and backlog run 1866 passed, 17 existing skips, 32556 warnings. Authenticated history and tenant RLS 24 passed. Final focused 81 passed, including SQLite and PostgreSQL. No new Ruff or Bandit findings. ADR-332 proposed. See Docs/superpowers/plans/2026-12-14-prompt-studio-saved-version-ablation.md for evidence. No live provider calls. Stage 4 Chatbook and Stage 5 release gates remain, admission defaults off.
Stage 4 in progress in isolated tldw_chatbook codex/studio-ablation-16162 from 4091f528aa. ADR assessment: server ADR-332 governs the protocol. Use Chatbook ADR-040 for private active-user state and ADR-150/161 for the shared modal. No new client architecture decision. Scope pending submissions to authenticated server user, endpoint, project and profile.
Stage 4 complete locally. Chatbook c2aef32579, 1fd2eafa5b and 7e23421d65 on codex/studio-ablation-16162 implement policy-checked adapters, approved four-way launches, private restart recovery, report inspection and explicit version choice. Local review fixes cover stale approval, concurrent writes, coverage gaps, invalid receipts and stale report selection. Final focused run 373 passed. Overlapping UI and layout run 241 passed with two modal inventory warnings. CSS sync and diff checks clean, no new Ruff or Bandit findings (six existing B904 diagnostics, test assertions excluded). All eight synthetic SQLite outputs from server 9a4050b112a matched case and role. No Windows or full client run. Stage 5 authenticated contract and scaling gates remain open. New submissions remain off by default.
Stage 5 started in both existing worktrees. Verify the authenticated API and client, limits, concurrency, generated schema and release guides. ADR-332 remains proposed. New submissions stay disabled.
ADR required. Updated proposed Docs/ADR/332-prompt-studio-four-variant-scoring.md under ADR-055 after a SQLite checkpoint rewrote 8,187,904 bytes of WAL pages. Separate private SQLite snapshots reduced this to 163,840 bytes. PostgreSQL keeps existing RLS. Both 1,000-case benchmarks passed with 800 graded cells, concurrent edit and paired cancellation, bounded checkpoint and report, and 413 before oversize dispatch. Measured 20 paired checkpoints per backend for comparison. Full numbers, scope and limitations are in the plan. No flag was enabled outside tests.
AC 1 verified by the dual-backend HTTP replay and provider spy. Six eligible groups gave two held-out cases and eight calls at the same model settings. Removing each identical demonstration block restored its own control. AC 2 verified with disjoint training evidence, alias and exclusion tests, reopening, gains, regressions, failures and eight bound outputs. AC 3 verified with winner and tie matrices, incomplete and cancelled publication, two-account denial, and explicit choice of version 3 despite a recommendation of version 4. A lost receipt replayed the original key. SQLite fixture parity and the separate JWT adapter journey both passed. New admissions remain disabled pending coordinated operator rollout. No external deployment, PR or real provider use.
Server implementation 250f6ccda4e33080eaa24df9ba8067406081ddea including SQLite storage 60a8fe8e9cd. Chatbook b8fb00a424de0e143f4ed687afe49d57c4684002. The focused server regression run passed 208 tests. The overlapping storage, migration and export run passed 52, the authenticated run passed 24, the dual-backend scale run passed two and the final cross-repository fixture check passed four. The final Chatbook selection passed 377 tests. These targeted runs had no skips. They used deterministic provider responses on macOS. Production deployment, real provider costs and Windows behavior were outside this verification. No new Ruff or Bandit findings across both branches, excluding test assertions from Bandit. Existing diagnostics remain documented in the plan. Compared with fresh merge-base export, only two new paths and unchanged paired requirements. Local verification complete. Human-authored change summary and linked reviews remain publication gates.
Draft preparation against dev 24a74f014f8. Companion https://github.com/rmusser01/tldw_chatbook/pull/4244. Retained newer startup, quota and tenant-lock changes. Regenerated the API fingerprint, confirming only the preview and create paths were added. Local review reproduced missing-checkpoint failures during publication and detail reads. Added fail-closed handling and HTTP 409 with regression coverage. Integrated Studio and RLS selection passed 217 tests, paired worker and optimizer selection passed 113. CI-pinned Ruff (42 files) and mypy (27) passed with no added errors. Bandit comparison found no new findings. Proposed ADR-332 still governs this protocol. Human-written Change summary required before merge.
Linked drafts https://github.com/rmusser01/tldw_server/pull/5696 and https://github.com/rmusser01/tldw_chatbook/pull/4244 target dev. Final focused server selection including both missing-checkpoint regressions and the cross-repository fixture passed 253 tests. Chatbook passed all four checks that ran, with 24 skipped. Both remain drafts with the feature disabled by default.
Pre-merge Superpowers review replaced Qodo at requester direction. Requester waived the human-written Change summary on #5696. Fixed manual-example handling, retained trusted training evidence on round trips, restricted experiment history to summary metrics and bound receipts to reviewed settings and approvals. Both stores passed 108 focused tests including the Chatbook HTTP fixture. Client validates decisions and mismatched receipts, labels blocked variants and handles removed controls after awaits. No ADR change beyond proposed ADR-332.
Superpowers follow-up found explanation-only edits could remove training identity. Preserved the saved metadata when source case, inputs and outputs still match, with 110 server tests passing on the final focused selection. Chatbook 5a11a8e6c1 passed 385 tests and the Textual worker contract with no new violations. Superpowers re-review cleared the client. Both diffs have no added Bandit or Ruff findings and server mypy passes.
PR #5696 passed required checks before dev advanced to 96d45727aff. Resolved the generated fingerprint conflict by regenerating the merged contract. Only the two expected Studio routes differ from dev. The integrated 158-test selection passed, including the Chatbook fixture and backlog checks.
After #5695 updated the published ADR index, restored parity with the source index. Both indexes add only ADR-332 against dev. Verified the corrected 8b23719f71 fingerprint and path union with supported FastAPI 0.165.2.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented the saved-version four-way comparison across Studio and Chatbook. Explicit approval binds shared training examples to a recoverable job. Users can inspect verified answers before choosing a version. The original is retained for tied, incomplete or stopped runs. SQLite stores frozen inputs separately to avoid repeated large writes. Verified both database backends, authentication, lost receipts and mounted client recovery. All acceptance criteria passed locally. The feature remains disabled by default.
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
