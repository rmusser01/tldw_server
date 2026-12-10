---
id: TASK-16153
title: Score Prompt Studio bootstrap candidates on held-out cases
status: In Progress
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
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The bootstrap optimizer currently derives demonstrations and evaluates the resulting prompt using the same selected case IDs. Give users a reproducible comparison on examples withheld from demonstration selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Before selecting demonstrations the run fixes disjoint training and evaluation case sets, records their membership and case revisions or content fingerprints, and can explain any unscorable split.
- [ ] #2 Baseline and challenger run on identical held-out cases, metric and model settings. The report retains the denominator and identifies per-case gains, regressions, unchanged outcomes and execution failures.
- [ ] #3 The original remains the recommended version on a tie, loss, or insufficient evidence. Historical runs without a recorded split remain readable and are identified as such.
- [ ] #4 Automated checks cover deterministic splits, zero overlap, too few eligible cases, ties, a regression and a provider failure. Retrying a run cannot silently score edited case content as the original split.
- [ ] #5 Studio automatically produces a reproducible split and previews both sets, their case counts and membership before model calls. Launch uses exactly the previewed case contents or requests a fresh preview if they changed.
- [ ] #6 Unused variables cannot separate identical rendered tasks. Equivalent cases count once and conflicting grading contracts are excluded with reasons. Pre-launch signature edits invalidate the preview and post-launch edits leave the accepted snapshot stable.
- [ ] #7 Actual provider messages in legacy and structured candidates contain only eligible training demonstrations. A captured exact case supplies the reviewer-approved answer. Ordinary zero-score or empty results cannot supply an example.
- [ ] #8 A launch retried before or after Jobs insertion resolves to the same optimization, snapshot and job ID. Concurrent exact replays converge and changed content under the same key conflicts.
- [ ] #9 Report graded, failed and not_run per side. Count a graded zero toward coverage and publish both means only when all held-out pairs are graded. Retain the original when any pair is incomplete.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The user selected an automatic reproducible split with a preview for the first release. Start with BootstrapOptimizer.optimize and the durable optimization result. Derive and display membership before provider work. Reuse the frozen membership and inputs for both versions and for a retry. Record the seed or split rule, metric and case fingerprints. When too few cases remain, explain what is missing and leave single-input comparisons available. ADR required: yes for durable split provenance and score interpretation. ADR-055 governs Studio persistence. ADR-133 provides a related Evaluations precedent.
Design and implementation plan drafted on 2026-12-10. Stages 3 and 4 cover automatic preview, snapshot admission, execution and paired reporting. The server work can start alongside TASK-16152. ADR required: yes. Proposed ADR-154 records the held-out scoring contract. Implementation is pending.
Stages 3 and 4 now specify rendered-input grouping, frozen signatures, approved demonstrations, durable idempotent dispatch and per-side outcomes. End-to-end worker tests inspect actual model messages, faults on either side of enqueue and graded zeros, timeouts and interrupted runs. ADR required: yes. Proposed Docs/ADR/154-prompt-studio-held-out-bootstrap-scoring.md defines the protocol. TASK-16155 follows delivery of all three prerequisite tasks.
Implemented the reproducible split preview, accepted snapshot, recoverable Jobs receipt and paired candidate scoring. The UI-to-worker check reopened the same report and run IDs after refreshing a stale preview.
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
