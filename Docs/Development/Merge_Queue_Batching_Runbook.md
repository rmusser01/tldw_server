# Merge queue batching: owner runbook

For the repository owner. It sets up and switches on batching for the `dev` merge queue (TASK-15790,
[ADR-111](../ADR/111-merge-queue-batching.md), spec `Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md`).

Nothing here is needed while `MERGE_QUEUE_BATCH` is unset: the queue behaves exactly as it does today.

Do the steps in order. Steps 1-5 change settings and are safe at any time, because nothing uses them until step 8.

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
5. Delete the local `.pem` copy once it is stored.

## 3. Edit the `dev` rulesets (three edits)

Under **Settings → Rules → Rulesets**:

1. **`frontend-license-gate-dev` (19362594): remove its "Require a pull request before merging" rule.** Keep its
   required status check (`frontend-license-policy/trusted/dev`). Its bypass list stays empty.
2. **Create a ruleset `dev-pull-request-required`.**
   - Enforcement: Active. Target: branch `dev` (include `refs/heads/dev`).
   - Rule: **Require a pull request before merging**, with exactly the parameters the old rule had:
     - 0 approvals;
     - dismiss stale approvals on push;
     - require approval for unattributed (Copilot) changes;
     - allowed merge method **Merge** only;
     - no thread resolution.
   - Bypass list: **only the `tldw-merge-queue` App**, mode **Always allow**.
3. **`dev-core-required-gates` (21824526): add the rules Block force pushes (`non_fast_forward`) and Restrict
   deletions (`deletion`).** Do not add the App to its bypass list: the App must meet the required checks like
   everyone else. Leave its existing bypass entry as it is.

Check the result with `gh api repos/rmusser01/tldw_server/rules/branches/dev`. It should list the 7 required checks
(strict), the license check, `pull_request`, `non_fast_forward` and `deletion`.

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

The trial checks the platform facts the design relies on. It has two phases.

### Phase A, by hand, on a scratch branch with dev's rules

1. **Set up the scratch branch.** Create `queue-trial` from `dev`. Copy the three dev rulesets (after step 3) so that
   they target `refs/heads/queue-trial` instead; the copy of `dev-pull-request-required` keeps the App as its only
   bypass actor.
2. **Get an App installation token on your machine.** One way is the `gh token` extension:

   ```bash
   gh extension install Link-/gh-token
   TOKEN=$(gh token generate --app-id <id> --key app.pem --installation-id <id> --token-only)
   ```

3. **Run the checks below.** Use your own `gh` login except where the App token is named.

| # | Check | How | Expect |
|---|---|---|---|
| T2 | The App's fast-forward is refused without green checks and accepted with them | Push a commit `X` (child of `queue-trial`, no checks) to a scratch branch, then run `GH_TOKEN=$TOKEN gh api -X PATCH repos/rmusser01/tldw_server/git/refs/heads/queue-trial -f sha=X -F force=false`. Repeat with a child commit whose 7 required checks and license status are green (for example, a throwaway PR into `queue-trial` that ran CI) | First refused ("required status check … is expected"), second accepted |
| T3 | A PR is marked merged when its head lands | The throwaway PR from T2 | It shows **Merged** right after the accepted update |
| T4 | The App's update starts push workflows | The Actions tab after T2 | `push` runs where a workflow listens on `queue-trial` (add a trivial one to the trial branch if none does) |
| T5 | The merge API and the claim behave as the code expects | `gh api -X POST repos/rmusser01/tldw_server/merges -f base=queue/build-trial -f head=<sha>`; then `gh api -X POST repos/rmusser01/tldw_server/git/refs -f ref=refs/heads/queue/lock-trial -f sha=<sha>`, twice | A merge commit (HTTP 201); the second claim answers 422 "Reference already exists" |

If T2 refuses even with green checks (a ruleset that does not evaluate checks on a direct update), stop. The fallback
is to have the App merge the batch PR (ADR-111's alternatives), which is a code change.

Afterwards, delete `queue-trial`, its rulesets, the scratch branches and the trial PR.

### Phase B, live, the first batch with `MERGE_QUEUE_BATCH_MAX=2`

These checks need the queue's own `GITHUB_TOKEN` and the real `dev`. Arm two low-risk PRs, set `MERGE_QUEUE_BATCH=on`
(step 8), and watch. Setting `MERGE_QUEUE_BATCH=off` aborts at once. Nothing lands unless every check passes, and `dev`
only ever moves forward to a commit that GitHub checked.

| # | Check | Expect |
|---|---|---|
| T1 | The draft batch PR's runs are held and get approved | `action_required` runs approved by the queue; their checks show on the candidate |
| T6 | The bots leave the draft alone | No CodeRabbit or Qodo threads on the batch PR |
| T7 | The license batch status on the candidate satisfies the license rule | `frontend-license-policy/trusted/dev` success on the candidate; `queue-land` accepted |

## 7. A `dry` day

```bash
gh variable set MERGE_QUEUE_BATCH --body dry
```

For about a day, read the `Merge queue` job summaries and logs (`batch plan: #a, #b`, `not batched: …`). Compare them
with what lands. Nothing is built or changed.

## 8. On

```bash
gh variable set MERGE_QUEUE_BATCH --body on
```

Watch the first batch end to end. You should see, in order:

1. a draft `[merge-queue batch]` PR;
2. approved gate runs on it;
3. the license batch status;
4. watch kicks;
5. `Merge queue land` in a `security-required` run;
6. `dev` fast-forwarded, and the members marked merged.

Raise `MERGE_QUEUE_BATCH_MAX` to 4 after a clean week.

## Rollback

```bash
gh variable set MERGE_QUEUE_BATCH --body off
```

This takes effect at the next queue run; the one-at-a-time queue carries on.

- **Leftovers.** An open batch PR and the `queue/batch`, `queue/build-*` and `queue/lock-*` branches are inert. Close
  the PR and delete the branches by hand.
- **Removing the App entirely.** Uninstall it, delete the environment, and restore the PR rule into
  `frontend-license-gate-dev`. The `queue-land` job then never runs, because it needs `MERGE_QUEUE_BATCH=on`.

## Day-to-day rule for agent sessions

While `MERGE_QUEUE=on`, land a PR only by arming it (`gh pr merge <n> --auto --merge`). Never merge directly, never
`--admin`, and never hand-merge into `dev`. Only the owner bypasses, and only to fix something broken.
