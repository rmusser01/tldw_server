# ADR-111: The dev merge queue batches, and lands a batch with a GitHub App token

**Status:** Proposed
**Date:** 2026-11-30
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (approved batching 2026-11-30). This ADR becomes Accepted when
`MERGE_QUEUE_BATCH` is `on` for all traffic.
**Related task:** TASK-15790
**Related spec/plan:** `Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md`;
`Docs/Development/Merge_Queue_Batching_Runbook.md`
**Amends:** [ADR-063](063-in-repo-merge-queue.md)

## Decision

The queue may test up to `MERGE_QUEUE_BATCH_MAX` armed PRs together and land them at once.

- **Build and test.** The queue builds a candidate, dev's tip plus one merge commit per member, on `queue/batch` with
  the built-in token. CI runs on the candidate through a draft batch PR, whose held runs the queue approves as it does
  after a rebase.
- **Land.** When everything required is green, one job (`security-required.yml`'s `queue-land`) fast-forwards `dev`
  to the candidate with a GitHub App installation token (Contents: write), never forced. GitHub then marks every
  member merged.
- **Batches that do not land.** A red batch, a landing refused twice, a candidate held from landing three times, or a
  license status that never appears sends the members through the one-at-a-time path.
- **Errors.** A transient GitHub error (a 5xx, a rate limit, a network failure) keeps the batch and tries again
  shortly, at most twice for one candidate; the third sends its members solo. Any other error on the batch path is
  shown as a workflow warning, abandons the batch, and lets the one-at-a-time path run, so batching never stops the
  queue.
- **The switch.** `MERGE_QUEUE_BATCH` (unset/`off`, `dry`, `on`) is the switch. Unset is today's queue, unchanged.

This **amends ADR-063's rule that the queue uses only `GITHUB_TOKEN` and holds no App key**. The amended rule has three
parts:

1. The App key lives only in the `merge-queue` environment, restricted to `dev`.
2. Only `queue-land` reads it.
3. The token makes one kind of write: a non-forced update of `refs/heads/dev` to a candidate the queue built and saw
   green.

The queue still never arms auto-merge and never merges a PR through GitHub's merge API.

## Context

- **The ceiling.** Strict up-to-date protection limits landing to one PR per required CI cycle, about 3 an hour, when
  PRs merge through GitHub's merge button. Every merge writes a commit that the next PR lacks.
- **The runner pool.** About 40 concurrent jobs are shared with tldw_chatbook and often throttled. Each landed PR costs
  about 1.2 full required cycles.
- **No native queue.** GitHub's merge queue is limited to organization-owned public repositories and to Enterprise
  Cloud.
- **What `GITHUB_TOKEN` cannot do.**
  - Rulesets cannot list GitHub Actions as a bypass actor.
  - A push made with `GITHUB_TOKEN` starts no workflow, which would silence `dev`'s post-merge workflows and the
    queue's own wake.
  - It may not write new workflow-file content.
  - So a fast-forward of `dev` needs a different identity.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Stacked rebase (PR2 on PR1, …) | After PR1's merge commit, PR2 is behind under strict and needs a fresh run anyway. |
| Speculative parallel candidates | Still needs a fast-forward landing, and K concurrent cycles of up to 89 jobs swamp a 40-job pool. |
| A batch PR merged with `GITHUB_TOKEN` | The merge starts no `push: dev` workflow. Each would have to be dispatched by hand, with different event semantics. |
| Merging members into the front PR's branch | Rewrites one author's PR with others' work, and the license gate would judge them all under one author. |
| A batch PR merged by the App (no bypass) | Viable. It is the fallback if a ruleset does not evaluate required checks on a direct update. It adds an extra merge commit and needs Pull requests: write. |
| A fine-grained PAT | It acts as the owner, an admin whom the rules do not fence. |
| Moving the repository to an organization for the native queue | Possible later; it is a much larger change. |
| Bisecting red batches | Halving was modelled at 1.5x and suspect-first at 1.7x, against 1.6x for "red → every member solo". The simpler rule needs no state between batches. |

## Consequences

- **Throughput and cost.** Modelled at the measured failure rates (about 0.08 persistent, about 0.04 flaky), a batch of
  4 lands about 1.6 times as many PRs an hour, with about 40 % fewer CI cycles per landed PR.
- **Per-PR rules.** A batched PR is merged indirectly, so GitHub checks no per-PR rule on it. The candidate's
  required checks and the queue's own checks take their place.
- **Which PR-rule parameters a batched PR skips.** It is never merged through its own PR, so it skips every parameter
  of dev's "Require a pull request before merging" rule:
  - `required_approving_review_count` (0 today);
  - `dismiss_stale_reviews_on_push`;
  - `require_code_owner_review`;
  - `require_last_push_approval`;
  - `required_review_thread_resolution` (off today);
  - `require_extra_approval_for_unattributed_changes` (on: one more approval for unattributed Copilot PRs);
  - `allowed_merge_methods` (merge only; each member still lands as a merge commit).

  The queue does not ask the owner to accept that. By default it never batches or lands a PR whose `reviewDecision`
  is `REVIEW_REQUIRED` or `CHANGES_REQUESTED`, and the trial (T8) checks that the field reflects those parameters.
  The landing checks also refuse while dev's `pull_request` rule sets a parameter outside this list, requires thread
  resolution, names required reviewers, or does not allow merge commits: the first two are not shown by
  `reviewDecision`, and each member lands as a merge commit. Planning checks the same, so batching pauses (and the
  one-at-a-time path runs) rather than spending a CI cycle on a batch that could not land.
- **Hand-made merges.** A merge pushed to `queue/batch` by hand could carry content its parents do not. Both the
  license gate's batch mode and the landing checks re-merge every member with `git merge-tree` on a blobless clone,
  and fail closed on any difference.
- **Who can be batched.** PRs that change workflow files, carry `ci:full` or `run-e2e`, or are not green on their own
  head are never batched.
- **Waking.** A passing required run still wakes nothing. Until the single required check's tick also fires on success
  for `queue/batch`, a chain of watch kicks follows a candidate, one runner at a time.
- **Settings.** The owner creates:
  - the App and the environment;
  - a ruleset for dev's PR rule, with the App as its only bypass actor;
  - `non_fast_forward` and `deletion` rules for `dev`.

  The PR rule is added before the old one is removed. The owner's own admin bypass is unchanged.
- **The App key.** It is a maintainer credential. Besides a fast-forward of `dev` to an already-green commit, it
  could:
  - move unprotected branches, including an armed PR's head, whose next green CI the queue would land;
  - create releases, which start the image-publishing workflows. An optional tag ruleset limits tag creation to the
    owner.
- **Agent rule.** While `MERGE_QUEUE=on`, agent sessions land PRs only by arming them. Merges outside the queue
  invalidate whole batches.

## Follow-up

- Run the trial (spec section 10) on a scratch branch with dev's rules, then `dry` for a day, then `on` with a maximum
  of 2, then 4.
- After TASK-15788, add the success tick for `queue/batch` heads and drop the watch chain to a fallback.
- Set this ADR to Accepted when batching is on for all traffic.
