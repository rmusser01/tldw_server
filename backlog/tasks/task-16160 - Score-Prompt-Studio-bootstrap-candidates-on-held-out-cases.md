---
id: TASK-16160
title: Score Prompt Studio bootstrap candidates on held-out cases
status: Done
labels:
- prompt-studio
- evaluation
references:
- https://github.com/shirkattack/PromptCraft/blob/f828959016d1b07ba4ffec66725433ae8256c37b/API/app/services/eval_service.py
- tldw_Server_API/app/core/Prompt_Management/prompt_studio/optimization_engine.py
- tldw_Server_API/app/core/Prompt_Management/prompt_studio/comparison_scores.py
- Docs/ADR/055-prompt-studio-db-single-implementation.md
- Docs/ADR/133-evaluation-recipe-dataset-snapshots.md
- Docs/Design/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md
- Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md
- Docs/ADR/154-prompt-studio-held-out-bootstrap-scoring.md
- https://github.com/rmusser01/tldw_server/pull/4454
- https://github.com/rmusser01/tldw_chatbook/pull/4059
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The bootstrap optimizer currently derives demonstrations and evaluates the resulting prompt using the same selected case IDs. Give users a reproducible comparison on examples withheld from demonstration selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Before selecting demonstrations the run fixes disjoint training and evaluation case sets, records their membership and case revisions or content fingerprints, and can explain any unscorable split.
- [x] #2 Baseline and challenger run on identical held-out cases, metric and model settings. The report retains the denominator and identifies per-case gains, regressions, unchanged outcomes and execution failures.
- [x] #3 The original remains the recommended version on a tie, loss, or insufficient evidence. Historical runs without a recorded split remain readable and are identified as such.
- [x] #4 Automated checks cover deterministic splits, zero overlap, too few eligible cases, ties, a regression and a provider failure. Retrying a run cannot silently score edited case content as the original split.
- [x] #5 Studio automatically produces a reproducible split and previews both sets, their case counts and membership before model calls. Launch uses exactly the previewed case contents or requests a fresh preview if they changed.
- [x] #6 Unused variables cannot separate identical rendered tasks. Equivalent cases count once and conflicting grading contracts are excluded with reasons. Pre-launch signature edits invalidate the preview and post-launch edits leave the accepted snapshot stable.
- [x] #7 Actual provider messages in legacy and structured candidates contain only eligible training demonstrations. A captured exact case supplies the reviewer-approved answer. Ordinary zero-score or empty results cannot supply an example.
- [x] #8 A launch retried before or after Jobs insertion resolves to the same optimization, snapshot and job ID. Concurrent exact replays converge and changed content under the same key conflicts.
- [x] #9 Report graded, failed and not_run per side. Count a graded zero toward coverage and publish both means only when all held-out pairs are graded. Retain the original when any pair is incomplete.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The user selected an automatic reproducible split with a preview for the first release. Start with BootstrapOptimizer.optimize and the durable optimization result. Derive and display membership before provider work. Reuse the frozen membership and inputs for both versions and for a retry. Record the seed or split rule, metric and case fingerprints. When too few cases remain, explain what is missing and leave single-input comparisons available. ADR required: yes for durable split provenance and score interpretation. ADR-055 governs Studio persistence. ADR-133 provides a related Evaluations precedent.
Design and implementation plan drafted on 2026-12-10. Stages 3 and 4 cover automatic preview, snapshot admission, execution and paired reporting. The server work can start alongside TASK-16159. ADR required: yes. Proposed ADR-154 records the held-out scoring contract. Implementation is pending.
Stages 3 and 4 now specify rendered-input grouping, frozen signatures, approved demonstrations, durable idempotent dispatch and per-side outcomes. End-to-end worker tests inspect actual model messages, faults on either side of enqueue and graded zeros, timeouts and interrupted runs. ADR required: yes. Proposed Docs/ADR/154-prompt-studio-held-out-bootstrap-scoring.md defines the protocol. TASK-16162 follows delivery of all three prerequisite tasks.
Implemented the reproducible split preview, accepted snapshot, recoverable Jobs receipt and paired candidate scoring. The UI-to-worker check reopened the same report and run IDs after refreshing a stale preview.
Server 7ad81426a0; Chatbook a9a6f5d27e and 494f8894b8. Verification is recorded in Docs/superpowers/plans/2026-12-10-prompt-studio-compare-save-and-held-out-scoring.md. The scoped server and client scans introduced no new Ruff or Bandit findings. The Jobs worker gate passed 144 tests, including cancellation, in-flight account revocation and concurrent publication. Stage 5 used a deterministic model transport.
PR #4454 review reproduced six failures. A cancelled or revoked run could recommend a candidate after scoring its last pair. Running and terminal reports now keep the source until completion commits. Saved candidates use a separate copy of the signature scored under proposed ADR-154. Re-rendered legacy and structured prompts match their scored messages. All 283 tests in 17 files passed with SQLite and PostgreSQL, including a competing cancellation during commit. No new Ruff or Bandit diagnostics.
PR #4454 review on b0173ea3e7. The checked-in API contract omitted the bootstrap preview and prompt lineage routes. Refreshed the two artifacts under ADR-069, with no new architecture decision. Comparing full exports with dev found two new paths and six new schemas. Existing required request fields did not change. OpenAPI fingerprint and path checks pass, rich TypeScript generated, 58 focused artifact, endpoint and documentation tests passed. No additional Bandit or Ruff findings across 43 Python files. The inherited Jobs completion NameError still affects worker runs on both database backends. All 283 Prompt Studio tests passed in the prior 00966ac09e integration trial with the two-line repair in #5046. Keep auto-merge off pending that repair.
Rebased #4454 on 121f3a9aaf. Regenerated and rechecked the ADR-069 fingerprint and path union. The combined API has 2,308 paths and 3,582 schemas, including preview and lineage. Against dev alone, 260 tests passed. The SQLite and PostgreSQL MCTS cases still hit the inherited undefined require_live_lease. No runtime or test changes in this rebase. The combined verification with #4454, #4555 and the runtime fix from #5046 passed all 467 cases. No additional Ruff or Bandit findings from rebasing. No new ADR required. Keep auto-merge off until the Jobs repair lands.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Studio previews the reproducible training and held-out groups, records exclusions, and binds a launch to its reviewed contents. One recoverable job measures one candidate on the same cases as the baseline. Incomplete coverage, ties, prior training evidence and unusable demonstrations cannot promote a candidate.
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
