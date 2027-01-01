# Merge queue batching: owner runbook

For the repository owner. It sets up and switches on batching for the `dev` merge queue (TASK-15790,
[ADR-111](../ADR/111-merge-queue-batching.md), spec `Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md`).

Nothing here is needed while `MERGE_QUEUE_BATCH` is unset: the queue behaves exactly as it does today.

Before starting the rollout, complete the `dev` [ruleset transition](CI_REQUIRED_GATES.md#ruleset-transition)
to `All required checks pass (v1)`. The batch queue uses the aggregate and the trusted license check. It
refuses to batch while `dev` still requires the seven transition checks.

Do the steps in order.

- Steps 1, 2 and 4–6 change settings and are safe at any time: nothing uses them until step 8, and each edit keeps
  `dev` protected throughout.
- Step 3, the trial, comes before any change to `dev`'s rulesets. If it fails, nothing on `dev` has changed.

## 1. Create the GitHub App

1. Go to **Settings → Developer settings → GitHub Apps → New GitHub App** on the `rmusser01` account.
2. Name it, for example `tldw-merge-queue`. Set any homepage URL. Clear **Webhook → Active**.
3. Repository permissions:
   - **Contents: Read and write**. This is the only write it needs.
   - **Metadata: Read-only** (mandatory).
   - Leave everything else at **No access**. In particular, do not grant **Workflows**, **Pull requests** or
     **Administration**.
4. Set **Where can this GitHub App be installed?** to **Only on this account**. Create it.
5. Note the **App ID** and the **Client ID**, and generate a **private key** (a `.pem` file, called `app.pem` below).
6. Choose **Install App → Only select repositories → `tldw_server`**. Note the **installation ID** (the number at the
   end of the installation's settings URL).

## 2. Create the `merge-queue` environment

1. Go to **tldw_server → Settings → Environments → New environment**, named `merge-queue`.
2. Under **Deployment branches and tags**, choose **Selected branches and tags** and add the rule `dev` (branch). No
   other branch.
3. Leave required reviewers off: the job must run unattended.
4. Add two **environment secrets**:
   - `MQ_APP_CLIENT_ID`: the App's Client ID;
   - `MQ_APP_PRIVATE_KEY`: the whole `.pem` contents.
5. Keep `app.pem` on your machine only for the trial (step 3), which deletes it at the end.

## 3. Trial (never on dev)

The trial checks the platform facts the design relies on, on scratch branches, before anything on `dev` changes. Only
dev's own gates produce required checks, and they run only for PRs into `main` or `dev`, so the green commit comes
from a throwaway PR **into dev** that is closed unmerged.

**Get an App installation token on your machine,** for example with the `gh token` extension:

```bash
gh extension install Link-/gh-token
TOKEN=$(gh token generate --app-id <App ID> --key app.pem --installation-id <installation ID> --token-only)
R=repos/rmusser01/tldw_server
```

### T2–T4: the App's update of a protected branch

The App has no Workflows permission, and GitHub refuses such an App any ref update that changes a workflow file. So
the trial's workflow goes onto `queue-trial` first, by you, and every commit the App moves the branch to differs from
that start, `D'`, only outside `.github/workflows/`. No answer below can then come from the missing permission.

1. **Start `queue-trial` at dev's tip `D`, plus the trial's workflow, `D'`.** Do this before any ruleset targets it:

   ```bash
   git fetch origin dev && git switch -c queue-trial origin/dev
   cat > .github/workflows/queue-trial-push.yml <<'YAML'
   name: queue-trial-push
   on:
     push:
       branches: [queue-trial]
   jobs:
     ok:
       runs-on: ubuntu-latest
       steps:
         - run: echo ok
   YAML
   git add .github/workflows/queue-trial-push.yml && git commit -m "queue trial: a push workflow"
   git push origin queue-trial      # queue-trial is now at D'
   ```

2. **Copy dev's rules onto `queue-trial`, as step 4 will leave them on `dev`.** Three rulesets, each targeting only
   `refs/heads/queue-trial`:

   ```bash
   only_trial='{ref_name: {include: ["refs/heads/queue-trial"], exclude: []}}'
   # dev's required checks (same contexts, same strict policy), plus no force push and no deletion; no bypass.
   gh api $R/rulesets/21824526 | jq "{name: \"queue-trial-gates\", target, enforcement, conditions: $only_trial,
     rules: ([.rules[] | select(.type == \"required_status_checks\")] + [{type: \"non_fast_forward\"}, {type: \"deletion\"}]),
     bypass_actors: []}" | gh api -X POST $R/rulesets --input -
   # dev's license check; no bypass.
   gh api $R/rulesets/19362594 | jq "{name: \"queue-trial-license\", target, enforcement, conditions: $only_trial,
     rules: [.rules[] | select(.type == \"required_status_checks\")], bypass_actors: []}" | gh api -X POST $R/rulesets --input -
   # dev's PR rule, with the App as the only bypass actor, and no other rule.
   gh api $R/rulesets/19362594 | jq "{name: \"queue-trial-pr\", target, enforcement, conditions: $only_trial,
     rules: [.rules[] | select(.type == \"pull_request\")],
     bypass_actors: [{actor_id: <App ID>, actor_type: \"Integration\", bypass_mode: \"always\"}]}" | gh api -X POST $R/rulesets --input -
   ```

   Note the three ruleset IDs the commands print; the trial deletes them at the end.
3. **Push a branch `trial-h`** with one commit `H` on top of `D'` that changes one file outside `.github/` (for example
   a line in `Docs/queue-trial.md`). Open a PR from `trial-h` **into dev**, and do not arm it. Let its required checks
   and license status go green on `H`. The PR's diff also shows the trial workflow; it is never merged.
4. **Open a second PR** from `trial-h` **into `queue-trial`, as a draft** (`gh pr create --draft`), as the queue's
   batch PR is. T3 watches it.
5. **Push a branch `trial-x`** with a commit `X` on top of `D'`, again outside `.github/`, that no CI ran on.
6. **Push a branch `trial-t8`** with a commit `T` on top of `D'`, again outside `.github/`, and open a PR from it into
   `queue-trial`. T8 uses it; once T2b moves `queue-trial`, this PR is behind.
7. Run the checks below with the App token, in this order, recording each answer:

| # | Command (`GH_TOKEN=$TOKEN gh api …`) | Expect |
|---|---|---|
| T2a | `-X PATCH $R/git/refs/heads/queue-trial -f sha=X -F force=false` | Refused: a required status check is expected |
| T2b | the same with `sha=H` | Accepted: `queue-trial` is at `H` |
| T2c | `-X PATCH $R/git/refs/heads/queue-trial -f sha=D' -F force=true` | Refused, and the error names the force-push rule (`Cannot force-push to this branch`) |
| T2d | `-X DELETE $R/git/refs/heads/queue-trial` | Refused, and the error names the deletion rule (`Cannot delete this branch`) |
| T3 | After T2b, look at the draft PR from `trial-h` into `queue-trial` | **Merged**, although it is a draft |
| T4 | After T2b, look at the Actions tab | A `push` run of `queue-trial-push.yml` on `queue-trial` at `H` |

- **If T2a is accepted, or T2b refused** (a ruleset that does not evaluate checks on a direct update), stop. The
  fallback is to have the App merge the batch PR (ADR-111's alternatives), which is a code change.
- **If T3's draft PR stays open,** batching still works: the queue closes a batch PR that GitHub did not mark merged
  10 minutes after its hand-over. Record it; step 8 then shows the batch PR closed, not merged.
- **If T2c or T2d is refused, but its error names only other rules** (for example only the status checks, since `D'`
  has none), it does not pass: the rule step 4 adds to `dev` was not shown to hold. Stop and check the
  `queue-trial-gates` ruleset.

### T5 and T8's rebase: the built-in token's writes

T5 must run with an Actions token, not your login. Push a branch `trial-t5` from `dev` with this one workflow. A push
runs the branch's own copy of the file, so it needs nothing on `main`. Fill in:

- `OLD`: a `dev` commit from before the newest change to `.github/workflows/`;
- `M`: an open PR's head that changes no workflow file;
- `T8_PR`: the number of the PR from `trial-t8` into `queue-trial`.

```yaml
name: queue-trial-t5
on:
  push:
    branches: [trial-t5]
permissions:
  contents: write
  pull-requests: write
jobs:
  t5:
    runs-on: ubuntu-latest
    env:
      GH_TOKEN: ${{ github.token }}
      R: repos/${{ github.repository }}
      OLD: <OLD sha>
      M: <M sha>
      T8_PR: <PR number>
    steps:
      - name: The ref writes the queue makes, each with the answer it expects
        run: |
          set -euo pipefail
          # want <HTTP status> <gh api arguments>: fail unless GitHub answers with exactly that status.
          want() {
            local status=$1; shift
            gh api -i "$@" > out.txt 2> err.txt || true
            local got; got=$(sed -n '1s/^HTTP\/[0-9.]* \([0-9]*\).*/\1/p' out.txt)
            echo "gh api $* -> HTTP ${got:-none}, want $status"
            if [ "$got" != "$status" ]; then cat out.txt err.txt; exit 1; fi
          }
          D=$(gh api $R/git/ref/heads/dev --jq .object.sha)
          want 201 -X POST $R/git/refs -f ref=refs/heads/queue/trial-build -f sha=$D
          # The merges API answers 201 with the new merge commit, as the queue's build reads it.
          SHA=$(gh api -X POST $R/merges -f base=queue/trial-build -f head=$M --jq .sha)
          [[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "the merge returned no commit: '$SHA'"; exit 1; }
          # The queue then creates queue/batch fresh at that merge.
          want 201 -X POST $R/git/refs -f ref=refs/heads/queue/trial-batch -f sha=$SHA
          want 201 -X POST $R/git/refs -f ref=refs/heads/queue/trial-stale -f sha=$OLD
          # Moving a stale ref across dev's workflow changes is refused to this token, naming workflows.
          if gh api -X PATCH $R/git/refs/heads/queue/trial-stale -f sha=$D -F force=true > out.txt 2> err.txt; then
            echo "accepted: the queue's never-move rule is unneeded, but nothing breaks"
          else
            grep -qi workflow out.txt err.txt || { cat out.txt err.txt; exit 1; }
          fi
          want 201 -X POST $R/git/refs -f ref=refs/heads/queue/lock-trial -f sha=$D
          want 422 -X POST $R/git/refs -f ref=refs/heads/queue/lock-trial -f sha=$D
          grep -qi "already exists" out.txt err.txt
          for b in trial-build trial-batch trial-stale lock-trial; do want 204 -X DELETE $R/git/refs/heads/queue/$b; done
          # T8: rebase the trial PR with this token, exactly as the one-at-a-time queue rebases a front PR.
          id=$(gh pr view "$T8_PR" --repo "${{ github.repository }}" --json id --jq .id)
          gh api graphql -f query='mutation($id: ID!) { updatePullRequestBranch(input: {pullRequestId: $id,
            updateMethod: REBASE}) { pullRequest { headRefOid } } }' -f id="$id"
      - name: Clean up after a failure
        if: failure()
        run: |
          for b in trial-build trial-batch trial-stale lock-trial; do
            gh api -X DELETE $R/git/refs/heads/queue/$b || true
          done
```

The job fails at the first answer that differs from what it expects, and its log shows which.

- The refused PATCH of `queue/trial-stale` shows why the queue never moves `queue/batch` but creates it fresh. If
  that PATCH is accepted, the job says so and carries on; only that protection is unneeded.

### T8: review decisions

The queue never batches a PR whose `reviewDecision` is `REVIEW_REQUIRED` or `CHANGES_REQUESTED`. An indirect merge
skips the PR rule's parameters, so this check stands in for them. Both checks use the PR from `trial-t8` into
`queue-trial` and the `queue-trial-pr` ruleset.

1. **Required approvals.** Before T5, set `queue-trial-pr`'s required approvals to 1. Expect
   `gh pr view <T8_PR> --json reviewDecision` to read `REVIEW_REQUIRED`. Set it back to 0, and expect the field to be
   empty again.
2. **The unattributed-changes approval.** After T5 has rebased the PR with the Actions token, look at the PR's merge
   box and at `gh pr view <T8_PR> --json reviewDecision,commits`:
   - **the merge box asks for an approval and the field reads `REVIEW_REQUIRED`:** passes. The queue's own rebases are
     covered;
   - **the merge box asks for an approval, but the field does not:** stop. A batch would merge such a PR without that
     approval, so batching stays off until the queue excludes PRs with commits that are not their author's (a code
     change);
   - **the merge box asks for nothing:** this parameter does not count the queue's rebases, so batching skips nothing
     here. Record it.

### Afterwards

- close the PRs into dev and from `trial-t8` **unmerged**;
- delete the three `queue-trial-*` rulesets (`gh api -X DELETE $R/rulesets/<id>`), then the branches `trial-h`,
  `trial-x`, `trial-t8`, `trial-t5` and `queue-trial`;
- delete `app.pem` from your machine. The key now lives only in the `merge-queue` environment; if it is ever needed
  again, generate a new one and revoke this one.

## 4. Edit the `dev` rulesets (three edits, in this order)

Under **Settings → Rules → Rulesets**. Do them in this order. Each step adds before anything is removed, and `dev` has
no classic branch protection to cover a gap.

1. **Create a ruleset `dev-pull-request-required`.**
   - Enforcement: Active. Target: branch `dev` (include `refs/heads/dev`).
   - Rule: **Require a pull request before merging**, with exactly the parameters the old rule has:
     - 0 approvals;
     - dismiss stale approvals on push;
     - require approval for unattributed (Copilot) changes;
     - allowed merge method **Merge** only;
     - no thread resolution.
   - No other rule. The App bypasses everything in this ruleset, so anything else added here would not apply to it.
   - Bypass list: **only the `tldw-merge-queue` App**, mode **Always allow**.
2. **`dev-core-required-gates` (21824526): add the rules Block force pushes (`non_fast_forward`) and Restrict
   deletions (`deletion`).** Do not add the App to its bypass list: the App must meet the required checks, and may
   neither force-push nor delete `dev`. Leave its existing bypass entry as it is.
3. **Only now, in `frontend-license-gate-dev` (19362594), remove its "Require a pull request before merging" rule.**
   Keep its required status check (`frontend-license-policy/trusted/dev`). Its bypass list stays empty.

Check the result with `gh api repos/rmusser01/tldw_server/rules/branches/dev`. It should list:

- the required aggregate check, `All required checks pass (v1)`, in strict mode;
- the license check;
- `pull_request`;
- `non_fast_forward` and `deletion`.

The queue refuses to land while dev's `pull_request` rule has a parameter it does not know, requires thread resolution,
names required reviewers, or does not allow merge commits. If you ever change that rule, check a batch's
`queue-land` log for `pull request rule`.

**Optional:** add a tag ruleset limiting `refs/tags/**` creation to the owner. That is target tags `**`, rule
**Restrict creations**, and a bypass for the Repository admin role. A leaked App key then cannot create a release,
which would start the image-publishing workflows.

## 5. Variables

Do not set `MERGE_QUEUE_BATCH` yet. `MERGE_QUEUE_BATCH_MAX` can be set now:

```bash
gh variable set MERGE_QUEUE_BATCH_MAX --body 2   # start at 2; raise to 4 after a clean week
```

## 6. Review bots

The batch PR is a draft titled `[merge-queue batch] #a #b ...` from branch `queue/batch`. Its review threads block
nothing, but they are noise.

- **CodeRabbit** skips drafts by default. To be explicit, add `reviews.auto_review.ignore_title_keywords:
  ["[merge-queue batch]"]` to a `.coderabbit.yaml`, or set the same in the CodeRabbit dashboard.
- **Qodo:** in its repository settings, ignore PRs from source branches matching `queue/.*`, or with that title
  prefix.

## 7. A `dry` day

```bash
gh variable set MERGE_QUEUE_BATCH --body dry
```

For about a day, read the `Merge queue` job summaries and logs (`batch plan: #a, #b`, `not batched: …`). Compare them
with what lands. Nothing is built or changed.

## 8. On, with the first batch watched (T1, T6, T7)

With `MERGE_QUEUE_BATCH_MAX=2` and two low-risk PRs armed:

```bash
gh variable set MERGE_QUEUE_BATCH --body on
```

Watch the first batch end to end. You should see, in order:

1. a draft `[merge-queue batch]` PR;
2. **T1:** the queue approves its held gate runs, and their checks show on the candidate;
3. **T7:** the license batch status `frontend-license-policy/trusted/dev` succeeds on the candidate;
4. watch kicks;
5. **T6:** no CodeRabbit or Qodo threads on the batch PR;
6. `Merge queue land` in a `security-required` run;
7. `dev` fast-forwarded, and the members and the batch PR marked merged. A batch PR GitHub leaves open is closed
   by the queue about 10 minutes later.

Setting `MERGE_QUEUE_BATCH=off` aborts at once. Nothing lands unless every check passes, and `dev` only ever moves
forward to a commit that GitHub checked.

- **If `queue-land` waits for a runner,** the batch waits with it, however long that takes: the queue watches that run,
  and nothing goes solo while it is live. After an hour each queue run shows a `Merge queue batch` warning: check the
  `merge-queue` environment for a required reviewer or wait timer (step 2 sets neither).
- **If the landing is refused:** `queue-land` shows red. The kick queued behind it decides as soon as that run ends,
  and hands the candidate over once more. If the second hand-over does not land either, the members go solo, each with
  a comment.
- **A transient GitHub error** (a 5xx, a rate limit) keeps the batch, and a watch kick tries again a few minutes later.
  The third such error for one candidate sends its members solo, so an outage costs at most two extra kicks.
- **`batching paused`** as a `Merge queue batch` warning means dev's rules require something a batch cannot meet (a
  context the queue does not judge, or a pull request rule parameter ADR-111 has not weighed). The one-at-a-time
  queue carries on; batching resumes by itself once the rule is back.
- **Any other error on the batch path** shows as a `Merge queue batch` warning on the run and in its summary. It
  abandons the batch, and the one-at-a-time queue carries on.

Raise `MERGE_QUEUE_BATCH_MAX` to 4 after a clean week.

## Rollback

```bash
gh variable set MERGE_QUEUE_BATCH --body off
```

This takes effect at the next queue run; the one-at-a-time queue carries on.

- **Leftovers.** An open batch PR and the `queue/batch`, `queue/build-*` and `queue/lock-*` branches are inert. Close
  the PR and delete the branches by hand.
- **Removing the App entirely**, in this order, so `dev` always keeps a PR rule:
  1. restore the "Require a pull request before merging" rule (same parameters) into `frontend-license-gate-dev`;
  2. delete the `dev-pull-request-required` ruleset;
  3. uninstall the App and delete the `merge-queue` environment.

  The `non_fast_forward` and `deletion` rules can stay. The `queue-land` job never runs without
  `MERGE_QUEUE_BATCH=on`.

## Day-to-day rule for agent sessions

While `MERGE_QUEUE=on`, land a PR only by arming it (`gh pr merge <n> --auto --merge`). Never merge directly, never
`--admin`, and never hand-merge into `dev`. Only the owner bypasses, and only to fix something broken.
