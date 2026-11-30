# Merge queue batching: owner runbook

For the repository owner. It sets up and switches on batching for the `dev` merge queue (TASK-15790,
[ADR-111](../ADR/111-merge-queue-batching.md), spec `Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md`).

Nothing here is needed while `MERGE_QUEUE_BATCH` is unset: the queue behaves exactly as it does today.

Do the steps in order. Steps 1-5 change settings and are safe at any time: nothing uses them until step 8, and each
edit keeps `dev` protected throughout.

## 1. Create the GitHub App

1. Go to **Settings → Developer settings → GitHub Apps → New GitHub App** on the `rmusser01` account.
2. Name it, for example `tldw-merge-queue`. Set any homepage URL. Clear **Webhook → Active**.
3. Repository permissions:
   - **Contents: Read and write**. This is the only write it needs.
   - **Metadata: Read-only** (mandatory).
   - Leave everything else at **No access**. In particular, do not grant **Workflows**, **Pull requests** or
     **Administration**.
4. Set **Where can this GitHub App be installed?** to **Only on this account**. Create it.
5. Note the **Client ID** and generate a **private key** (a `.pem` file).
6. Choose **Install App → Only select repositories → `tldw_server`**.

## 2. Create the `merge-queue` environment

1. Go to **tldw_server → Settings → Environments → New environment**, named `merge-queue`.
2. Under **Deployment branches and tags**, choose **Selected branches and tags** and add the rule `dev` (branch). No
   other branch.
3. Leave required reviewers off: the job must run unattended.
4. Add two **environment secrets**:
   - `MQ_APP_CLIENT_ID`: the App's Client ID;
   - `MQ_APP_PRIVATE_KEY`: the whole `.pem` contents.
5. Delete the local `.pem` copy once it is stored. Keep one copy offline only if you need it for the trial (step 6).

## 3. Edit the `dev` rulesets (three edits, in this order)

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
   - Bypass list: **only the `tldw-merge-queue` App**, mode **Always allow**.
2. **`dev-core-required-gates` (21824526): add the rules Block force pushes (`non_fast_forward`) and Restrict
   deletions (`deletion`).** Do not add the App to its bypass list: the App must meet the required checks, and may
   neither force-push nor delete `dev`. Leave its existing bypass entry as it is.
3. **Only now, in `frontend-license-gate-dev` (19362594), remove its "Require a pull request before merging" rule.**
   Keep its required status check (`frontend-license-policy/trusted/dev`). Its bypass list stays empty.

Check the result with `gh api repos/rmusser01/tldw_server/rules/branches/dev`. It should list:

- the required checks, strict: the 7 gate contexts today, or the single aggregate check once TASK-15788's ruleset
  switch is done;
- the license check;
- `pull_request`;
- `non_fast_forward` and `deletion`.

**Optional:** add a tag ruleset limiting `refs/tags/**` creation to the owner. That is target tags `**`, rule
**Restrict creations**, and a bypass for the Repository admin role. A leaked App key then cannot create a release,
which would start the image-publishing workflows.

## 4. Variables

Do not set `MERGE_QUEUE_BATCH` yet. `MERGE_QUEUE_BATCH_MAX` can be set now:

```bash
gh variable set MERGE_QUEUE_BATCH_MAX --body 2   # start at 2; raise to 4 after a clean week
```

## 5. Review bots

The batch PR is a draft titled `[merge-queue batch] #a #b ...` from branch `queue/batch`. Its review threads block
nothing, but they are noise.

- **CodeRabbit** skips drafts by default. To be explicit, add `reviews.auto_review.ignore_title_keywords:
  ["[merge-queue batch]"]` to a `.coderabbit.yaml`, or set the same in the CodeRabbit dashboard.
- **Qodo:** in its repository settings, ignore PRs from source branches matching `queue/.*`, or with that title
  prefix.

## 6. Trial (never on dev)

The trial checks the platform facts the design relies on, on scratch branches. Only dev's own gates produce required
checks, and they run only for PRs into `main` or `dev`, so the green commit comes from a throwaway PR **into dev**
that is closed unmerged.

**Get an App installation token on your machine,** for example with the `gh token` extension:

```bash
gh extension install Link-/gh-token
TOKEN=$(gh token generate --app-id <id> --key app.pem --installation-id <id> --token-only)
```

### T2–T4: the App's update of a protected branch

1. **Create `queue-trial` at dev's tip `D`.** Copy the three dev rulesets (after step 3) so that they target
   `refs/heads/queue-trial`. The copy of `dev-pull-request-required` keeps the App as its only bypass actor; the
   required-checks copy keeps the same contexts and strict.
2. **Push a branch `trial-h`** with one commit `H` on top of `D`. `H` adds a trivial workflow,
   `.github/workflows/queue-trial-push.yml`, with `on: push: branches: [queue-trial]` and one `run: echo ok` job.
   Open a PR from `trial-h` **into dev**, and do not arm it. Let its required checks and license status go green on
   `H`.
3. **Open a second PR** from `trial-h` **into `queue-trial`**. T3 watches it.
4. **Push a branch `trial-x`** with a commit `X` on top of `D` that no CI ran on.
5. Run the checks below with the App token, recording each answer:

| # | Command (`GH_TOKEN=$TOKEN gh api …`) | Expect |
|---|---|---|
| T2a | `-X PATCH repos/rmusser01/tldw_server/git/refs/heads/queue-trial -f sha=X -F force=false` | Refused: a required status check is expected |
| T2b | the same with `sha=H` | Accepted: `queue-trial` is at `H` |
| T2c | `-X PATCH …/git/refs/heads/queue-trial -f sha=D -F force=true` | Refused (`non_fast_forward`) |
| T2d | `-X DELETE …/git/refs/heads/queue-trial` | Refused (`deletion`) |
| T3 | After T2b, look at the PR into `queue-trial` | **Merged** |
| T4 | After T2b, look at the Actions tab | A `push` run of `queue-trial-push.yml` on `queue-trial` |

If T2a is accepted, or T2b refused (a ruleset that does not evaluate checks on a direct update), stop. The fallback is
to have the App merge the batch PR (ADR-111's alternatives), which is a code change.

Afterwards:

- close the PR into dev **unmerged**;
- delete `trial-h`, `trial-x`, `queue-trial` and its rulesets.

### T5: the built-in token's ref writes

T5 must run with an Actions token, not your login. Push a branch `trial-t5` from `dev` with this one workflow. A push
runs the branch's own copy of the file, so it needs nothing on `main`. Pick `OLD`, a `dev` commit from before the
newest change to `.github/workflows/`, and `M`, an open PR's head that changes no workflow file.

```yaml
name: queue-trial-t5
on:
  push:
    branches: [trial-t5]
permissions:
  contents: write
jobs:
  t5:
    runs-on: ubuntu-latest
    env:
      GH_TOKEN: ${{ github.token }}
      R: ${{ github.repository }}
      OLD: <OLD sha>
      M: <M sha>
    steps:
      - run: |
          set -x
          D=$(gh api repos/$R/git/ref/heads/dev --jq .object.sha)
          gh api -X POST repos/$R/git/refs -f ref=refs/heads/queue/trial-batch -f sha=$D            # expect 201
          gh api -X POST repos/$R/git/refs -f ref=refs/heads/queue/trial-build -f sha=$D            # expect 201
          gh api -X POST repos/$R/merges -f base=queue/trial-build -f head=$M                       # expect 201
          gh api -X POST repos/$R/git/refs -f ref=refs/heads/queue/trial-stale -f sha=$OLD          # expect 201
          gh api -X PATCH repos/$R/git/refs/heads/queue/trial-stale -f sha=$D -F force=true || true # expect refused: workflow
          gh api -X POST repos/$R/git/refs -f ref=refs/heads/queue/lock-trial -f sha=$D             # expect 201
          gh api -X POST repos/$R/git/refs -f ref=refs/heads/queue/lock-trial -f sha=$D || true     # expect 422 already exists
          for b in trial-batch trial-build trial-stale lock-trial; do gh api -X DELETE repos/$R/git/refs/heads/queue/$b || true; done
```

Expect every line as commented.

- The refused PATCH of `queue/trial-stale` shows why the queue never moves `queue/batch` but creates it fresh. If
  that PATCH is accepted, nothing breaks; only that protection is unneeded.
- Afterwards, delete `trial-t5`.

### T8: review decisions

The queue never batches a PR whose `reviewDecision` is `REVIEW_REQUIRED` or `CHANGES_REQUESTED`. An indirect merge
skips the PR rule's parameters, so this check stands in for them.

- Check that the field follows the rules: in a scratch ruleset copy that requires 1 approval, an unreviewed PR into it
  shows `gh pr view <n> --json reviewDecision` = `REVIEW_REQUIRED`.
- If a Copilot-authored PR exists, check that the unattributed-changes approval shows the same way.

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
7. `dev` fast-forwarded, and the members marked merged.

Setting `MERGE_QUEUE_BATCH=off` aborts at once. Nothing lands unless every check passes, and `dev` only ever moves
forward to a commit that GitHub checked.

- **If the landing is refused:** `queue-land` shows red. Five minutes later the queue sends the members solo with a
  comment.
- **Any error on the batch path** abandons the batch, and the one-at-a-time queue carries on.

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
