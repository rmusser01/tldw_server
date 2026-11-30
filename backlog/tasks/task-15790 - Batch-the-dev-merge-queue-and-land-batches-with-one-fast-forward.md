---
id: TASK-15790
title: Batch the dev merge queue and land batches with one fast-forward
status: In Progress
labels:
- ci
- merge-queue
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The in-repo merge queue (ADR-063) lands at most one PR per required CI cycle, about 3 an hour, because strict up-to-date protection makes every merge put the next PR behind. GitHub's native merge queue, which batches, is limited to organization-owned public repositories. The owner approved batching on 2026-11-30.

The queue builds a candidate, dev's tip plus one merge commit per member, on queue/batch with the built-in token. CI runs on it through a draft batch PR, whose held runs the queue approves as it does after a rebase. When every required context is green, one job fast-forwards dev to the candidate with a GitHub App token (Contents: write), and GitHub marks every member merged. A red batch sends its members through the one-at-a-time path.

The switch is MERGE_QUEUE_BATCH (unset/off, dry, on). Unset or off is today's queue, unchanged.

Spec: Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md. ADR-111 amends ADR-063's no-App-key rule. Owner runbook: Docs/Development/Merge_Queue_Batching_Runbook.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With MERGE_QUEUE_BATCH unset, off or unreadable, merge_queue.run decides and calls exactly as before, table-tested over every decide_front case in dry and on modes
- [x] #2 Helper_Scripts/ci/merge_queue_batch.py plans, builds (merges API onto a run-unique scratch branch, a claim ref against racing runs), tests (draft batch PR, held-run approval limited to the recorded candidate on queue/batch, license batch dispatch, watch kicks), decides (land, watch, license, rebuild, solo, abandon) and lands a batch
- [x] #3 The App token exists only in security-required.yml's queue-land job: merge-queue environment, dev-ref dispatch only, both switches on, create-github-app-token pinned by SHA with permission-contents: write. Its one write is a non-forced PATCH of refs/heads/dev, after land re-verifies the candidate with the built-in token
- [x] #4 frontend-license-gate.yml judges a batch candidate member by member, each with its own author (license_gate_batch.py, protected policy code). The pull_request_target audit job skips only the queue's own batch PR
- [x] #5 Guard, plan, action, workflow-shape and license-batch tests run in backend-required's contract step
- [ ] #6 The owner settings in the runbook are applied, and the trial (T1-T7) passes before MERGE_QUEUE_BATCH=on
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Branch.** ci/merge-queue-batch is stacked on ci/license-first-in-changes (PR #3759). Not pushed.

**merge_queue.py stays a small edit.**
- run() gains batch_mode. When it is set, merge_queue_batch.advance goes first, and its None means the one-at-a-time pass runs as before.
- main() passes MERGE_QUEUE_BATCH, and runs a watch kick's wait (WAIT_RUN=watch-<run id>). Plain-digit WAIT_RUN is unchanged.
- The batch module reads mq.CONTEXTS, ALL_CONTEXTS and GATE_WORKFLOWS at call time, so TASK-15788's single aggregate check needs no batch change. land refuses when dev's rules require a context the queue does not judge.

**Workflows.**
- security-required.yml queue-kick gains a step id, outputs.land, the two batch variables and MERGE_QUEUE_LANDER, plus the new queue-land job.
- merge-queue.yml passes the two batch variables.
- frontend-license-gate.yml gains the batch input, the dispatch job's batch != 'true' guard, the audit job's skip of the queue batch PR, and the batch job.
- backend-required.yml's contract step lists the five new test files.

**Waking.** A passing required run wakes nothing: each gate tick fires on failure only. A candidate is therefore followed by watch kicks: a kick with wait_run=watch-<run id> waits, polling once a minute for at most 9 minutes, then decides. Once TASK-15788's aggregate queue-tick also fires on success for queue/batch heads, the chain can become a fallback.

**Failure policy.** Red sends every member solo: a batch-solo comment on its head, after which it is not batched again. This was modelled at 1.6x for a batch of 4 at the measured p=0.08 and f=0.04, against 1.5x for halving and 1.7x for suspect-first, and it needs no state between batches.

**Racing runs.** A landing wakes a push run plus one closed run per member. queue/lock-<digest> lets exactly one of them build. The digest covers base, previous candidate, members and a 15-minute window, so a run that died after claiming blocks that batch for one window at most.

**Review round (2026-11-30, verdict "with fixes").** Fixed as new commits; each item below has tests.
- I1, one module copy. `python -m` ran merge_queue as __main__, a second module copy. Both __main__ blocks now run main() in the importable module (runpy tests).
- I2, batching never stops the queue.
  - Any batch-path GhError abandons the batch, best-effort: the claim is released, the batch PR closed, and queue/batch deleted. The one-at-a-time pass then runs.
  - queue/batch is created fresh per build and deleted on close, never moved.
  - A foreign PR from queue/batch pauses batching.
- I3, no stuck states.
  - The manifest records land_at, land_attempts and license_dispatches.
  - A green candidate handed over but not landed after LAND_GRACE (5 minutes) goes solo.
  - A license status missing after 2 dispatches goes solo.
  - The kick runs verify_landing before the hand-over.
  - queue-land exits 1 when it does not land.
- I4, no laundering through hand-made merges. batch_trees.py re-merges every member with git merge-tree --write-tree on a blobless full-history clone, and fails closed on any tree difference. Both the license batch evaluate and verify_landing run it. It is tested against real git with clean, evil, conflicting and wrong-parent merges.
- I5 and I6, runbook.
  - Phase A now follows the reviewer's recipe: a green throwaway PR into dev, closed unmerged, and the App's forced update and delete refused.
  - T5 runs from a push-triggered workflow with GITHUB_TOKEN.
  - The ruleset edits now add before they remove.
- I7, review decisions. Members whose reviewDecision is REVIEW_REQUIRED or CHANGES_REQUESTED are never batched or landed. ADR-111 lists the PR-rule parameters an indirect merge skips.
- Minor items.
  - merge_queue.main runs a watch wait only when batch_mode is on.
  - An UNKNOWN front is settled once for both passes, and WATCH_TRIES is now 7, so the kick's timeout holds.
  - Rebuilds keep titles and re-check labels, review decision and base; verify_landing re-checks them too.
  - The claim is released when a build fails.
  - The non-batch license dispatch job refuses the batch PR.
  - MQ_LAND_TOKEN is popped after it is read.
  - The leaked-key consequences now include pushes to armed PR branches and releases, and the runbook suggests an optional tag ruleset.
  - The runbook's rollback and step order are fixed.
  - _assert_exact_queue_land is also called from test_merge_queue_batch_workflows.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batching is built behind MERGE_QUEUE_BATCH, which ships unset, so the queue is unchanged until the owner applies the runbook's settings, runs the trial, and switches it on.

Verification (2026-11-30, local):
- tldw_Server_API/tests/CI: 1650 passed, 6 skipped after the review fixes (1383 passed, 6 skipped before the new files). The new files add 263 tests:
  - test_merge_queue_batch_plan: 78;
  - test_merge_queue_batch_actions: 122, of which 44 are the off-switch table;
  - test_merge_queue_batch_guards: 14;
  - test_merge_queue_batch_workflows: 11;
  - test_merge_queue_batch_trees: 11 (real git);
  - test_license_gate_batch: 27.
- actionlint 1.7.12 with shellcheck 0.11.0 is clean on every workflow.
- ruff is clean on the new files.
- bandit -q reports nothing on merge_queue_batch.py, license_gate_batch.py, batch_trees.py and merge_queue.py.

Not pushed.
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
