# Merge queue for `dev`: batching

- **Date:** 2026-11-30
- **Status:** Owner-approved direction (2026-11-30). Ships switched off (`MERGE_QUEUE_BATCH` unset).
- **Task:** TASK-15790. **ADR:** [ADR-111](../../ADR/111-merge-queue-batching.md), which amends ADR-063.
- **Amends:** `2026-10-04-merge-queue-design.md` and `2026-10-11-merge-queue-approve-held-runs-design.md`. Anything
  this document does not mention stays as written there.
- **Owner runbook:** `Docs/Development/Merge_Queue_Batching_Runbook.md`.

## 1. Why

The queue lands at most one PR per required CI cycle, about 3 PRs an hour at best. Strict up-to-date protection
imposes that ceiling for any PR merged through GitHub's merge button. Every merge writes a new commit, so the next PR
needs a new head and a new CI run.

GitHub's native merge queue would batch, but it is available only to organization-owned public repositories and to
Enterprise Cloud. This repository is owned by a user account.

Measured history (2026-11-21..29):

- About 0.08 of the queue's front heads failed CI twice.
- About 0.04 failed once and then passed.
- 57 % of the front attempts were superseded because `dev` moved under them.

Modelled at those rates, a batch of 4 lands about 1.6 times as many PRs an hour. It also needs about 40 % fewer CI
cycles per landed PR, which matters because the account's runner pool, about 40 concurrent jobs, is shared and
throttled.

## 2. Shape

A batch is up to `MERGE_QUEUE_BATCH_MAX` PRs from the front of the line (default 4, at most 6). It goes through three
steps.

1. **Build, with `GITHUB_TOKEN`.**
   - A run-unique scratch branch, `queue/build-<run>`, is set to dev's tip.
   - The current head of each member is merged onto it with `POST /repos/{owner}/{repo}/merges`. Each merge commit
     says `Merge pull request #N from …`, as GitHub's own merges do. Members are **not** rebased.
   - `queue/batch` is then created fresh at the result, the *candidate*, and never moved. Moving an old candidate's
     branch across a workflow-file change on `dev` is refused to the built-in token. A rebuild closes the old batch PR
     (which deletes `queue/batch`) and opens a new one.
2. **Test.**
   - A draft PR from `queue/batch` into `dev`, opened with `GITHUB_TOKEN`, carries the candidate. Its body ends in a
     manifest: base, candidate, members and their heads.
   - GitHub holds its `pull_request` runs because the token caused them ("approval-required state", GitHub docs). The
     queue approves the required gates' held runs and deletes the others, exactly as after a rebase.
   - The queue dispatches the license gate's batch mode on `dev` (section 6).
3. **Land.**
   - When every required context is green on the candidate, the queue kick runs every landing check (section 7)
     itself, records the hand-over in the manifest, and hands the candidate to a `queue-land` job.
   - That job fast-forwards `dev` to the candidate with a GitHub App installation token (Contents: write), never
     forced. GitHub enforces dev's required checks on that update.
   - GitHub marks each member PR, and the batch PR, merged ("indirect merges", GitHub docs).
   - The App's push starts `push: dev` workflows as a normal merge does, and so wakes the queue.

Only one thing is in flight at a time: one candidate, or one front PR on the one-at-a-time path. That path is
unchanged.

**Batching never stops the queue.** Errors on the batch path are of two kinds.

- **Transient** (`merge_queue._transient`: a 5xx, a rate limit, a network failure; 502s do happen here). The batch
  is kept, a bounded number of times, and a transient error that never clears (every queue run died on one 502 on
  2026-11-30) cannot hold a runner for ever:
  - an open batch: the pass ends with the decisions taken so far, so the one-at-a-time pass leaves the members
    alone. The manifest counts the keep (`kept`) and a `watch-0` kick tries again. The third keep (`KEEP_CAP`) sends
    the members solo instead, and a count that cannot be written wakes nothing;
  - nothing to count on (the batch PRs could not be read, a build failed part-way, or the batch PR has no
    manifest): the pass ends with no kick, and the next event reads it all again;
  - no batch open: the one-at-a-time pass runs.
- **Anything else** (GitHub refused, an answer the queue cannot read, a local failure such as the output file). It
  is shown as a workflow warning and a job-summary line, and abandons the batch, best-effort:
  - the build's claim is released;
  - the batch PR is closed, which deletes `queue/batch`; a stale `queue/batch` with no PR is deleted, but only once
    the PRs from it were read, since deleting it closes any PR from it;
  - the one-at-a-time pass runs in the same queue run.

An open PR from `queue/batch` that the queue did not open pauses batching.

## 3. Switches and tokens

| Variable | Values | Effect |
|---|---|---|
| `MERGE_QUEUE` | as today | The queue itself. Batching acts only when this is `on` too |
| `MERGE_QUEUE_BATCH` | unset/`off`, `dry`, `on` | Unset or `off` makes `merge_queue.run` byte-for-byte today's pass (table-tested over every `decide_front` case). `dry` logs batch plans and decisions. `on` acts |
| `MERGE_QUEUE_BATCH_MAX` | 2..6, default 4 | Largest batch |

- **Built-in token.** Everything except the landing uses the built-in token with the queue's existing permissions.
- **The App token.**
  - It exists in exactly one job, `security-required.yml`'s `queue-land`.
  - That job runs only after a kick dispatched on `dev`, only with both switches `on`, and only in the `merge-queue`
    environment, whose deployment branch policy admits `dev` alone. No pull-request run can reach the key.
  - The token is minted with `actions/create-github-app-token`, pinned by SHA (v3.4.0), and downscoped to
    `permission-contents: write`.
  - It is used by one function, `merge_queue_batch.land`, for one write: `PATCH refs/heads/dev` with `force: false`.
  - Guard tests pin all of this.
- **What a leaked key could do.** Contents: write, outside `dev`'s rules for the PR requirement only, allows:
  - fast-forwarding `dev` to a commit that already carries green required checks and license status. It cannot
    force-push or delete `dev`;
  - creating, moving or deleting unprotected branches;
  - pushing commits to an armed PR's branch. A push from write access leaves auto-merge armed, so the queue would
    test those commits and could land them;
  - creating tags and releases. A published release starts the image-publishing workflows (`publish-docker`, GHCR).
    The runbook's optional tag ruleset limits tag creation to the owner.

  Without Pull requests or Workflows permission it cannot open PRs or change CI. Treat the key as a maintainer
  credential.

## 4. Who is batched

The front PR must be `BEHIND` (an up-to-date front is already being tested or merged) and batchable. The front is
settled first if `UNKNOWN`. Later PRs join in arming order while batchable; a PR that is not batchable is skipped and
keeps its place. A batch needs at least 2 members.

A PR is not batchable when:

- it is `DIRTY`;
- it changes more than 100 files;
- it changes `.github/workflows/`: `GITHUB_TOKEN` may not merge new workflow content, and the App has no Workflows
  permission;
- it has the `ci:full` or `run-e2e` label, because only its own PR's CI reads them;
- its base is not `dev`;
- its `reviewDecision` is `REVIEW_REQUIRED` or `CHANGES_REQUESTED`. An indirect merge skips the PR rule's parameters
  (ADR-111 lists them), including the extra approval for unattributed changes, so a PR still waiting for a review the
  rule asks for is never batched;
- it carries a `batch-solo` comment on its head;
- its own required contexts are not all green on its own head. The check reads each gate workflow's newest
  `pull_request` run and the license status: two calls.

## 5. Deciding on an open batch (`decide_batch`, in order)

| State | Action |
|---|---|
| No readable manifest | Close the batch PR; the one-at-a-time pass runs in the same queue run |
| `dev` is at the candidate | **Landed**: nothing to do. GitHub marks the batch PR and the members merged, and their events wake the next pass. A batch PR still open (GitHub may not mark a draft merged) gets a `watch-0` kick, and once 10 minutes have passed since its hand-over (`LANDED_GRACE`) the queue closes it, best-effort, and the one-at-a-time pass runs |
| `queue/batch` or the PR head is not the manifest's candidate | Rebuild |
| A member left the line or has a new head | Rebuild without it; close if fewer than 2 remain |
| `dev` moved | Rebuild the same members on the new tip |
| Any required context failed | **Solo**: every member gets a `batch-solo` comment on its head (with the failed run links); the batch PR is closed; its runs are cancelled |
| License status missing, last dispatch older than 15 minutes | Dispatch the license batch mode again; after 2 dispatches, solo |
| A required run has not appeared 10 minutes after the build | Rebuild once (`no-run`), then solo |
| Running or missing | Watch |
| All green, already handed over (`land_attempts` ≥ 1), and that hand-over's run (`land_run`) is still live | Watch that run. `queue-land` may wait a long time for a runner; no fixed grace applies. After an hour (`LAND_SLOW`) each pass also shows a warning: a required reviewer or wait timer on the `merge-queue` environment would hold the job |
| All green, handed over, that run finished, `dev` not at the candidate | The fast-forward was refused or failed. Hand over once more (`LAND_TRIES` = 2); after the second, solo |
| All green | In the kick: verify (section 7). A tree or chain mismatch goes solo. A state problem (including a tree check that could not run) is a *hold*: recorded in the manifest, with a `watch-0` kick to look again; the third hold goes solo (`HOLD_CAP`). Otherwise record `land_at`, the attempt and `land_run` (this run's id), hand over, and dispatch a watch kick on this run. Elsewhere: wake a kick |

The watch kick on the hand-over's own run waits in the kick's concurrency group until that run, `queue-land` included,
has finished, and then decides at once: landed, hand over again, or solo. A refused landing wakes nothing else.

Rebuilds re-read every kept member's title, labels, review decision and base, and drop any member that is no longer
batchable. A label such as `ci:full` added mid-batch drops that member.

A red batch is not bisected. Its members go through the one-at-a-time path, where a failure is retried once and a
second failure evicts with today's `evict-failed-twice`. Modelled against halving and suspect-first splitting, this is
as good at these failure rates (1.6x against 1.5x and 1.7x at size 4), and it needs no state between batches.

**Racing queue runs.** A landing wakes a push run and one `closed` run per member. Before building, a run claims
`queue/lock-<digest>`. The digest covers the base, the previous candidate, the members' heads and a 15-minute window.
GitHub creates a ref only once, so exactly one run builds and the rest stand down without falling through to the
one-at-a-time path. Every build uses its own scratch branch and deletes it.

**Waking.** A passing required run wakes nothing: the gate ticks fire on failure only. A candidate's progress is
therefore followed by *watch kicks*: the normal kick, dispatched with `wait_run=watch-<run id>`.

- A watch kick waits, polling once a minute and for 7 minutes at most, for one live required run on the candidate (or
  the hand-over's run), then runs the queue. It reads the line, whose pages are retried after transient errors
  (TASK-15791: three tries a page, waiting 5 s and 15 s). It then makes one pass: the one-at-a-time pass with an
  UNKNOWN front settled once (2 minutes; a front the batch pass settled is not settled again) and its 4-minute
  budget, or a hand-over, whose tree check is bounded as a whole at 5 minutes (`TREE_BUDGET_S`). The kick's timeout
  is 25 minutes, more than `merge-queue.yml`'s 15: the worst case, a full watch and a 250-PR line whose every page
  needs every try, adds up to about 22.
- `watch-0` sleeps 3 minutes.
- GitHub keeps one kick running and one pending, so a chain costs one runner at a time.
- A failed gate's tick still wakes a kick as today.
- When the single-required-check orchestrator's `queue-tick` also fires on success for `queue/batch` heads, the chain
  is unnecessary (section 9).

## 6. The license gate's batch mode

The batch PR's author is `github-actions[bot]`, so judging it the way the audit job does would block every protected
path. `frontend-license-gate.yml` gains:

- **A `batch` dispatch input**, and a `frontend-license-gate-batch` job that runs on `dev` only. Its steps are
  `Helper_Scripts/ci/license_gate_batch.py resolve` and `evaluate`.
  - `resolve` checks the batch PR: open, into `dev`, from `queue/batch` in this repository, opened by the token, at the
    requested head. It then walks the candidate's first-parent chain to dev's tip. Every commit on it must be a
    two-parent merge whose second parent is the head of exactly one open PR into `dev`.
  - `evaluate` diffs each merge against its first parent: exactly the paths that member brought in. It judges those
    paths with **that member's** author.
  - Anything that does not resolve fails closed. The pending and publish steps are the audit job's, verbatim, except
    that the publisher skips an `unchecked` verdict.
- **Every merge is re-merged.** `evaluate` clones the candidate's full history blobless. Every member's merge must
  have exactly its two parents, and `git merge-tree --write-tree <first parent> <second parent>` must equal its tree
  (`batch_trees.py`), or the job fails closed. Without this, a hand-made merge on `queue/batch` with an owner PR's
  head as its second parent could carry protected changes, since an owner's member is never diffed.
  - git runs with no system or global configuration and reads no attributes (no file, the empty tree), so neither
    the runner's settings nor a `merge=` attribute on the candidate can change what a merge gives.
  - Every git command has a timeout, and one candidate's whole check is bounded at 5 minutes.
  - *Could not check* is kept apart from a mismatch. A clone, a blob fetch or a timeout that fails says nothing
    about the candidate: the verdict is `unchecked` and nothing is published, so the status stays pending, goes
    stale after 15 minutes, and the queue dispatches the batch mode again. One unchecked run fails nothing; a second
    for the same candidate uses up the two dispatches, and the members go solo.
- **The non-batch dispatch job refuses the batch PR** with an error and posts nothing.
- **A narrower audit job.** The `pull_request_target` audit job skips only the queue's own batch PR (head `queue/batch`,
  this repository, author `github-actions[bot]`), so a human edit to it cannot post a racing result.
- **Protected policy code.** `license_gate_batch.py` and `batch_trees.py` are added to the policy's protected paths.

## 7. Invariants

- **The queue's own pass never merges a PR or arms auto-merge.** Batch code never calls the PR merge API, never runs
  `git push`, and moves only `queue/` branches. The one exception is `land`'s fast-forward of `dev`.
- **Approval is limited to the candidate.** The queue approves a held run only when `merge_queue._queue_held` accepts
  it, it is on `queue/batch`, and it is at the recorded candidate.
- **The landing checks (`verify_landing`), run with the built-in token by the kick before the hand-over and by
  `queue-land` again before its write:**
  - the manifest, `queue/batch` and the batch PR head all name the candidate;
  - dev's tip is the manifest's base;
  - the candidate is exactly base + one merge per member, in order;
  - every member's merge is the clean merge of exactly its two parents. This is checked on a blobless clone with
    `git merge-tree`, as in section 6. A mismatch sends the members solo; a check that could not run is a hold;
  - every member is still armed, ready, same-repo, user-authored and on the same head, with base `dev`, no solo
    label, and no blocking review decision;
  - every judged context is `passed` on the candidate;
  - dev's rules require no context the queue does not judge;
  - dev's `pull_request` rules hold no parameter outside those ADR-111 weighs that is set (one that is off, such as
    `false` or an empty list, asks nothing), with thread resolution off, no named required reviewers, and merge
    commits allowed. Planning checks these two rule conditions too, once it has members: while either fails,
    batching pauses with a warning, and the one-at-a-time pass runs, so no CI cycle is spent on a batch that could
    not land;
  - after the tree check, `queue/batch`, `dev` and every member are read again, including each member's review
    decision, labels and base, so the write follows a fresh read.
- **`queue-land` exits 1 whenever it does not land**, so a refusal shows red.
- **What GitHub does not check on members.** For an indirect merge, GitHub checks no per-member rule. The candidate's
  checks cover the combined tree; `dev` requires no conversation resolution.

## 8. What changes, file by file

| File | Change |
|---|---|
| `Helper_Scripts/ci/merge_queue_batch.py` (new) | Everything above |
| `Helper_Scripts/ci/merge_queue.py` | `run(batch_mode=…)` lets `advance` go first when set, and does not settle again a front `advance` settled. `main` passes `MERGE_QUEUE_BATCH` and runs a watch kick's wait when batching is on. Its `__main__` block runs `main()` in the importable module, so `python -m` cannot leave the batch code with a second, unconfigured copy |
| `Helper_Scripts/ci/license_gate_batch.py` (new), `check_frontend_license_gate.py` | Section 6; the new script is protected |
| `Helper_Scripts/ci/batch_trees.py` (new) | The blobless clone and the `git merge-tree` re-merge of every member (sections 6 and 7); protected |
| `.github/workflows/security-required.yml` | `queue-kick`: step id, `outputs.land`, batch env, `MERGE_QUEUE_LANDER`. New `queue-land` job |
| `.github/workflows/merge-queue.yml` | Batch env on the queue step |
| `.github/workflows/frontend-license-gate.yml` | Section 6 |
| `.github/workflows/backend-required.yml` | The new test files join the contract step |

## 9. Coordination with the single required check (TASK-15788)

The batch module reads `merge_queue.CONTEXTS`, `ALL_CONTEXTS` and `GATE_WORKFLOWS` at call time. It therefore judges
whatever the queue judges: today 7 gates and the license status, after TASK-15788 one aggregate and the license
status. `land` refuses when dev's rules require a context the queue does not judge.

After TASK-15788, a one-line change makes the watch chain unnecessary: let the orchestrator's `queue-tick` also fire
when the aggregate passes on a `queue/batch` head. The chain then stays only as a fallback.

## 10. Trial before `on` (owner)

The runbook has the steps.

- T2–T4 are checked by hand with an App token. They need a commit that dev's gates made green, from a throwaway PR
  into `dev` closed unmerged, and a scratch branch `queue-trial` whose rulesets copy dev's. Never on `dev`.
- T5 runs with an Actions token, from a push-triggered workflow on a scratch branch.
- T8 is checked on a scratch ruleset.
- T1, T6 and T7 need the queue's own token and the real `dev`, so they are watched on the first live batch, with
  `MERGE_QUEUE_BATCH_MAX=2`. `MERGE_QUEUE_BATCH=off` aborts at once, and nothing lands unless every check passes.

- **T1.** A draft PR opened and updated by `GITHUB_TOKEN` gets held `pull_request` runs that the queue can approve, and
  their checks count on the candidate.
- **T2.** The App's non-forced ref update with the PR-rule bypass is accepted with green checks on the candidate and
  refused without them. This is the documented behaviour for classic protection; for rulesets it is to be verified.
  The App's forced update and its delete are both refused, each by its own rule. The trial's commits change no
  workflow file, so the App's missing Workflows permission cannot be the reason for any answer.
- **T3.** The members and the draft PR are marked merged right after the fast-forward, and their `closed` events run
  `merge-queue.yml`.
- **T4.** The App's ref update starts `push` workflows.
- **T5.** With `GITHUB_TOKEN`:
  - creating a `queue/` ref at dev's tip works;
  - `POST /merges` onto a `queue/` branch works, and a ref created at the merge it returns works;
  - moving a stale `queue/` ref across a dev workflow change is refused, which is why `queue/batch` is never moved;
  - a racing claim's `POST git/refs` answers 422 "already exists".
- **T6.** CodeRabbit and Qodo leave the draft batch PR alone once configured.
- **T7.** The license batch status on the candidate satisfies `frontend-license-gate-dev` for the update.
- **T8.** `reviewDecision` reads `REVIEW_REQUIRED` while a ruleset's required approval is missing. For the
  unattributed-changes approval, the trial stages the queue's own case: a trial PR rebased with `GITHUB_TOKEN`, as the
  one-at-a-time path rebases. If the merge box then asks for an approval, `reviewDecision` must read
  `REVIEW_REQUIRED` too.
