# Full-suite shard test lists out of ci.yml

Status: revised draft for owner review (2026-12-21). Nothing is built until the owner approves this
document. Revision 2 answers the owner's rejection of revision 1, which added checks to dev-PR CI, and
an outside review.

## Why

The dev merge queue (ADR-111, `Helper_Scripts/ci/merge_queue.py`) brings the front PR up to date with
the Actions token. It tries a server-side rebase first. When GitHub refuses that rebase for touching
workflow files, the queue evicts the PR with the slug `workflows` (`merge_queue.py` around line 1380),
and it never tries merging dev in. A rebase replays the PR's own commits, so a PR with any commit that
edits a file under `.github/workflows/` is evicted whenever it reaches the front behind a dev workflow
change. The PR is then re-armed at the back and waits a full queue cycle again.

- Since 2026-12-18 the queue made 47 such evictions against 269 merges. 45 of the 47 PRs changed
  nothing in workflow files except test-path lines in `ci.yml`.
- On 2026-12-21, 130 open dev PRs edit `ci.yml` (103 armed, 25 drafts); 119 of them edit no other
  workflow file. This is a lower bound: 17 open PRs list 100 or more files and their file lists were cut
  off.
- PRs edit those lines because the full-suite shards select tests by explicit path lists, many of them
  file by file, and `Helper_Scripts/ci/check_shard_coverage.py` fails when a test file is in no shard.
  The four non-Linux jobs share one YAML anchor, so one new test file is up to three identical edits
  (`linux-312`, `linux-313`, the anchor). The two newest such PRs, #5767 and #5745, make exactly
  three.

The owner asked (2026-12-21) for a written spec, independently reviewed and brought back before
anything is built, for moving those lists into a data file that `ci.yml` reads, including how the open
PRs that edit them get migrated. The owner left the approach to me.

Success: a PR that adds, moves or removes test files within existing shards touches neither
`.github/workflows/` nor anything outside `tldw_Server_API/`, so the queue rebases it like any other PR
and it triggers no CI lane that its test changes don't already trigger. Secondary: one edit per test
file instead of up to three.

## Constraint: nothing new in dev-PR CI

Dev-PR CI is sanity-only (ADR-106). The owner's rule (2026-11-21) is that fast-lane work runs only when
its paths change, and its cost is stated before anything is added. This design adds no job, step or
test to dev-PR CI, and it lowers today's cost:

- **Today.** A PR that adds a test edits `ci.yml`, so besides the backend lane (`tldw_Server_API/**`
  in `Helper_Scripts/ci/path_classifier.py`) it also triggers the CI-contract step of `pre-commit.yml`.
  That step builds a fresh venv and runs four contract test files whenever `.github/`,
  `Helper_Scripts/ci/` or `tldw_Server_API/tests/CI/` change.
- **After.** The data file lives under `tldw_Server_API/tests/`, so the same PR triggers only the
  backend lane it already triggers for its test files. The contract step no longer runs for it.
- **Where the new checks run.** All of them run in the full suite (nightly and release), in the
  coverage guard (in `ci.yml`, which doesn't run on dev PRs), and in the local gate
  (`run_local_ci.py`), which costs no runners. None go into the four contract-lane files. The one edit
  to those files is updating the existing `fetch-depth` assertion, which has to change because the
  expression changes.
- **The cost of this choice.** A bad data-file edit, such as a typo in a shard name, can merge to dev
  green. It's caught by the local gate before the push, and otherwise by the next nightly's guard and
  resolver, which fail loudly. That's the trade ADR-106 already makes for tests.

## Goals

- Shard test selections live in a file under `tldw_Server_API/tests/`. `ci.yml` keeps which shards
  each job runs and how they run.
- Every job runs exactly the same tests in the same shards before and after the move, proved
  mechanically.
- The coverage guard and the CI contract tests read the new file and keep their current assertions.
- Open PRs that edit shard paths in `ci.yml` can be ported by a script, not by hand.

## Non-goals

- Any addition to dev-PR CI (see the constraint above).
- Rebalancing shards, renaming them, or changing how many there are.
- Catch-all or auto-discovered shards.
- Making the coverage guard a required check, or running it on dev PRs.
- Changing `merge_queue.py`, its eviction rules, or batching.
- Moving other shard-specific `ci.yml` content (the `if:` and `install-ffmpeg` expressions that test
  `matrix.shard.name`).

## Anti-goals

These count as failure even if everything else works:

- A shard that runs nothing, or runs the whole suite, because a lookup missed. An empty `$TEST_PATHS`
  makes pytest fall back to its configured test paths (`pyproject.toml` around line 656), which would
  run everything in one 60-minute shard.
- A shard row in `ci.yml` with no selection, or a selection in the data file that no job runs, while
  the coverage guard stays green.
- A move PR edited by hand that is stale when it lands and silently drops a selection dev added in the
  meantime.
- A port that leaves any commit on a branch touching `.github/workflows/`. The queue's rebase would
  still be refused (see "Porting open PRs").

## How it works today

| Job (`jobs.<id>`) | Shards | Runs for | Checkout `fetch-depth` |
|---|---|---|---|
| `full-suite-linux-312-shards` | 222 | nightly and release | from `matrix.shard.paths` |
| `full-suite-linux-313-shards` | 221 | release | from `matrix.shard.paths` |
| `full-suite-macos-312-shards` | 196 | release | not set (depth 1) |
| `full-suite-windows-312-shards` | 196 | release | not set |
| `full-suite-os-313-release-shards` (`os: [macos-latest]`) | 196 | release | not set |
| `full-suite-windows-313-release-shards` (`os: [windows-latest]`) | 196 | release | not set |

The tiers come from each job's `if:` (`ci.yml` around lines 592 and 2472). None of these jobs runs on
dev PRs. These six are the only jobs in `ci.yml` with a `strategy.matrix.shard` key.

- **Anchors.** The four non-Linux jobs share their rows through the YAML anchor `shard: &native_os_shards`
  (`ci.yml` around line 4156, aliased at 5603, 5814 and 5995). Four `paths` blocks are anchors that
  other rows alias:
  - `&chacha_content_persona_paths`
  - `&media_ingestion_new_unit_core_paths`
  - `&product_evaluations_core_paths`
  - `&platform_services_core_paths`

  They're defined around lines 1040, 1463, 1770 and 2006.
- **Rows.** Each matrix row has `name` and `paths`. `paths` is a folded string of pytest arguments,
  including `--ignore-glob=` and `--deselect=` options. Some lines hold more than one path: in
  `gap-verified-9`, around line 698, `tests/Docs` and `tests/performance` share a line. On `linux-312`
  only, some rows also carry `postgres_image` (3 rows), `pgvector_required` (3) and `tz` (1).
- **Sharing.** There are 223 distinct shard names:
  - 195 run in all six jobs;
  - 26 run only in the two Linux jobs;
  - 1 runs only in `linux-312`;
  - 1 runs only in the four non-Linux jobs.
- **Differences between jobs.** Paths are the same in every job for every shared name except one.
  `platform-acp` runs the whole `tldw_Server_API/tests/Agent_Client_Protocol` directory in `linux-312`
  and three named files in the other five jobs. Four more names hold the same set of arguments in
  every job but not the same list:
  - in `chat-character-legacy-core`, `chat-character-unit-core` and `platform-services-startup`, one
    job repeats a file argument, which pytest 9 drops;
  - in `ai-chunking-templates`, the order differs.
- **Run steps.** Five step blocks, under three names, read `TEST_PATHS: ${{ matrix.shard.paths }}`:

  | Step name | Jobs | `ci.yml` (around) |
  |---|---|---|
  | "Run shard tests" | `linux-312`, `linux-313` | 2371, 4047 |
  | "Run OS shard tests" | `macos-312`, `windows-312` | 5515, 5726 |
  | "Run release OS shard tests" | `os-313-release`; `windows-313-release` through `*release_os_steps` | 5946 |

  All are `shell: bash` and expand `$TEST_PATHS` unquoted. That means bash word-splits the value and
  expands globs, such as `tests/Sync/test_sync_v2_personal_context_*.py`, before pytest sees them. The
  two Linux steps run `set +e` just before pytest (around lines 2385 and 4061).
- **`fetch-depth`.** Both Linux jobs use
  `fetch-depth: ${{ contains(matrix.shard.paths, 'tldw_Server_API/tests/Docs') && '0' || '1' }}`. Only
  `gap-verified-9` selects `tests/Docs`.
- **Readers of the parsed matrix `paths`.**
  - `Helper_Scripts/ci/check_shard_coverage.py` takes the union over every job's rows. Its
    `--write-baseline` header template (around lines 178–183), the baseline file's header and
    `shard_coverage_ignore.txt` line 1 all name `ci.yml`.
  - `tests/CI/test_required_workflow_contracts.py` has about ten partition tests, for example
    `test_db_management_partitions_cover_each_file_once`.
  - `tests/CI/test_server_ci_tiers.py` (around line 53).
  - `tests/CI/test_admin_ui_vitest_ratchet_workflow.py` (around line 471).
  - `tests/Notes_Graph/integration/test_semantic_vectors_pg.py` (around line 665).
  - `tests/CI/test_license_first_workflow_contracts.py` pins the `fetch-depth` expression (around line
    1412). This file is in the `pre-commit.yml` contract lane.
  - `tests/CI/test_native_pytest_diagnostics.py` checks for `$TEST_PATHS` in the run script (around
    line 168).
- **Where the guard runs.** Only in the `shard-coverage` job of `ci.yml`. That workflow triggers on PRs
  to `main`, on `workflow_dispatch` (nightly) and on `workflow_call` from `publish-docker.yml` and
  `publish-pypi.yml`. In each case the workflow file and the checkout come from the same commit, so
  `ci.yml` and the data file are always read at the same version.
- **Author guidance.** Neither `AGENTS.md` nor `.github/pull_request_template.md` mentions shards.
  Authors learn the rule from the guard's failure message (around line 197), the baseline header and
  `Docs/Development/CI-Speedups.md`.

## Approaches

1. **Selections in a data file, shard rows stay in `ci.yml` (chosen).** Each matrix row keeps its name
   and run settings. The run step looks up its arguments in the data file at run time.
   - Adding or moving a test edits only the data file.
   - It's one edit per file instead of up to three.
   - Only adding or removing a whole shard still edits `ci.yml`, and that's rare.
2. **Matrix generated from the data file.** A planning job reads the file and passes the matrix
   through `fromJSON`. Even new shards need no workflow edit. Rejected: it adds a job hop to every
   full-suite run and hides the shard list from the workflow, all to cover a rare case.
3. **Catch-all directory shards with `--deselect`, no data file.** New files in existing directories
   would be picked up automatically. Rejected: new directories and rebalancing still edit `ci.yml`, the
   three copies remain, and the catch-all shards grow until they hit the 60-minute limit.

## Design

### The data file: `tldw_Server_API/tests/full_suite_shards.yml`

It sits under `tldw_Server_API/tests/` so that a test PR touches no new CI lane (see the constraint).
pytest doesn't collect YAML. It's YAML because the selections need comments, and PyYAML is a core
dependency (`pyproject.toml`).

```yaml
# Which tests each full-suite shard runs. ci.yml lists the shards each job runs and how they run;
# this file says what each one selects. Adding or moving a test file edits only this file.
# One pytest argument per item, in the order pytest receives them. Shell globs are expanded by bash
# in the run step, as before.
version: 1
jobs:   # the full-suite job ids that read this file; the resolver rejects any other
  - full-suite-linux-312-shards
  - full-suite-linux-313-shards
  - full-suite-macos-312-shards
  - full-suite-windows-312-shards
  - full-suite-os-313-release-shards
  - full-suite-windows-313-release-shards
shards:
  gap-verified-1:
    paths:
      - tldw_Server_API/tests/Audiobooks
      - tldw_Server_API/tests/Image_Generation
  # Every other personal-context file, including new ones, lands here.
  sync-pc-rest:
    paths:
      - tldw_Server_API/tests/Sync/test_sync_v2_personal_context_*.py
      - --deselect=tldw_Server_API/tests/Sync/test_sync_v2_personal_context_conflicts.py
  platform-acp:
    paths:
      - tldw_Server_API/tests/Agent_Client_Protocol/test_mcp_result_context.py
      - tldw_Server_API/tests/Agent_Client_Protocol/test_mcp_result_context_benchmark.py
      - tldw_Server_API/tests/Agent_Client_Protocol/test_mcp_result_context_integration.py
    paths_by_job:
      full-suite-linux-312-shards:
        - tldw_Server_API/tests/Agent_Client_Protocol
```

- There's one entry per shard name. `paths` is a list of strings, one pytest argument each, with no
  whitespace inside an item and no duplicates within a shard.
- `paths_by_job` replaces `paths` for the jobs it names. Today only `platform-acp` needs it.
- Where jobs list the same arguments differently, the move keeps `linux-312`'s list without
  duplicates. pytest already drops repeated arguments, so only `ai-chunking-templates` changes
  collection order, and only on the jobs other than `linux-312`. The move PR says so. (My call: no
  ordering contract is known for it, and `paths_by_job` for an order difference would keep the
  duplication alive.)
- Comments in `ci.yml` that explain what a shard selects move to its entry in the data file. Comments
  that explain run settings stay in `ci.yml`.

### `ci.yml`

- **Rows.** Matrix rows keep `name` and their run settings (`postgres_image`, `pgvector_required`,
  `tz`), and lose `paths`. The `&native_os_shards` row anchor stays. The four `paths` anchors and their
  aliases go away with the lists.
- **Full history.** `gap-verified-9` gets `full_history: true` in both Linux jobs. Both `fetch-depth`
  expressions become `${{ matrix.shard.full_history == true && '0' || '1' }}`. The `== true` matters
  because the string `'false'` is truthy in Actions expressions.
- **Resolving the paths.** In each of the five run steps, before `set +e` and without `export`:

  ```bash
  TEST_PATHS="$(python Helper_Scripts/ci/full_suite_shards.py paths --job "$GITHUB_JOB" --shard "$SHARD_NAME")"
  TEST_PATHS="${TEST_PATHS%$'\r'}"
  [ -n "$TEST_PATHS" ] || { echo "::error::no test paths for $GITHUB_JOB/$SHARD_NAME"; exit 1; }
  ```

  The details matter:
  - `GITHUB_JOB` is the runner's job-id variable. `${{ github.job }}` is empty in a job-level `env`.
  - The assignment comes before `set +e`, and isn't prefixed with `export` (which would hide a failing
    command substitution), so a resolver failure stops the step under the default `-e`.
  - The `\r` strip is defence in depth for Windows, as in the `setup-python-deps` action.
  - The empty check enforces the first anti-goal even if the resolver misbehaves.
  - The step keeps today's unquoted `$TEST_PATHS` in the pytest command, so word splitting and glob
    expansion behave exactly as before.
  - The `TEST_PATHS` job `env` line goes away.
- **Unchanged.** The `media-legacy-free` step, which hard-codes its paths, stays as it is.

### `Helper_Scripts/ci/full_suite_shards.py`

The file uses only the standard library and PyYAML. It has:

- `load(path)`, which reads and checks `version`.
- `shard_paths(data, job, name) -> list[str]`. It raises when the job isn't in `jobs`, the shard is
  unknown, or the shard resolves to no arguments. Rejecting unknown job ids matters: an empty or wrong
  job id would otherwise quietly skip `paths_by_job`, shrinking `platform-acp` on `linux-312` to three
  files.
- `merged_matrix(ci_doc, data, job) -> list[dict]`, which returns the job's `ci.yml` rows with `paths`
  filled in as a space-joined string, the shape the rows have today. The guard and the contract tests
  read rows through this, so their assertions don't change.
- `validate(ci_doc, data) -> list[str]`. It treats every `ci.yml` job with a `strategy.matrix.shard`
  key as a full-suite job, not one matched by name. It reports these problems:
  1. a full-suite row with no selection;
  2. a data-file shard, or a `paths_by_job` job key, that no full-suite row uses, or a `jobs` list
     that differs from the full-suite jobs in `ci.yml`;
  3. a selection that resolves to no arguments;
  4. a list item that isn't a string, contains whitespace, or repeats within a shard;
  5. an unknown key at the top level or in a shard entry;
  6. `full_history` that isn't a YAML boolean;
  7. a shard that selects `tldw_Server_API/tests/Docs` without `full_history: true` in every job that
     runs it, or in a job whose checkout step doesn't read `matrix.shard.full_history`;
  8. a full-suite row in `ci.yml` that still has a `paths` key.
- A CLI with `paths --job --shard` and `validate`. `paths` writes LF-only bytes
  (`sys.stdout.buffer.write`), because Python's text stdout on Windows writes `\r\n`, and bash command
  substitution strips only the `\n`. Without this, the last argument of every Windows shard would
  carry a `\r` and fail collection.

### Coverage guard and local gate

- `check_shard_coverage.py` builds its patterns from `merged_matrix` over all full-suite jobs, with
  the same union semantics as today. It also runs `validate` and fails on any problem it reports.
- It keeps `--ci-file` and adds `--shards-file`, defaulting to the new file.
- For an uncovered test file, it tells the author to add the file to a shard in
  `tldw_Server_API/tests/full_suite_shards.yml`.
- Its `--write-baseline` header template, the baseline file's header and `shard_coverage_ignore.txt`
  line 1 name the data file instead of `ci.yml`.
- The guard joins `GUARD_SCRIPTS` in `Helper_Scripts/ci/run_local_ci.py`, so authors get its verdict
  locally before they push. It takes well under a second.
- The `shard-coverage` job in `ci.yml` is unchanged apart from the guard's new inputs.

### Tests

- Every test that reads `matrix.shard[...]["paths"]` switches to `merged_matrix`, so its assertions
  stay as they are. The sites are listed under "How it works today". None of them is in the contract
  lane except `test_license_first_workflow_contracts.py`. There the only change is that its existing
  `fetch-depth` assertion pins the new expression. Nothing is added to it.
- The new tests go in a new file, `tldw_Server_API/tests/CI/test_full_suite_shards.py`. It runs in the
  full suite's `tests/CI` shard, not in the contract lane. It covers:
  - each resolver failure: unknown job, empty job, unknown shard, empty selection;
  - `paths_by_job` overriding `paths`;
  - `paths` output containing no `\r`;
  - each `validate` rule, on a small fixture;
  - `validate` passing on the real `ci.yml` and data file;
  - every run step resolving before pytest, and no full-suite row keeping `paths`;
  - the port script, on fixture branches (below).

### Proving equivalence

The cutover PR carries a one-off check, with its output recorded in the PR body. For every full-suite
job and every shard, the old `ci.yml`'s `paths.split()`, with repeated arguments dropped, must equal
the resolver's output for the same job and shard, in order. `ai-chunking-templates` is compared as a
set on the jobs whose order differs. The check also confirms that:

- the rows without `paths` are unchanged;
- each job has the same shard count;
- `check_shard_coverage.py` reports the same result before and after.

The first nightly after landing is the live check for `linux-312`. The other five jobs run only for
the release tier, so the next release run is their first live check. The step is bash on every
platform, the Windows `\r` case is handled and unit-tested, and a lookup failure stops the shard
rather than letting it run the wrong tests. The PR says so.

### Two PRs

1. **Tooling.** It adds `full_suite_shards.py` with its `migrate` command, `port_shard_edits.py`, the
   new test file, the guard's support for the data file (dormant while `ci.yml` still has `paths`),
   and the local-gate hook. It touches no workflow file, so the queue lands it like any other PR, and
   the port script is built and tested before the cutover.
2. **Cutover.** It's generated by `migrate` on the latest dev and contains:
   - the data file and the `ci.yml` edits;
   - the guard and contract-test switch to `merged_matrix`;
   - the doc and `AGENTS.md` updates.

   Because it edits `ci.yml`, the queue can't update it. So right before it reaches the front, the
   builder re-runs `migrate` on the latest dev in a fresh dev merge, re-runs the equivalence check, and
   pushes. That's the owner's 2026-12-21 rule for armed PRs that edit `ci.yml`.

`migrate` is line-based, because PyYAML drops comments. It tokenizes each `paths` block with `split()`,
not line by line, and removes each `paths` anchor together with its aliases.

### Porting open PRs

When the cutover lands, every open PR that edits shard paths in `ci.yml` conflicts with dev. The queue
evicts a DIRTY PR when it reaches the front (`merge_queue.py` around line 293).

A port has to leave a linear branch on which no commit touches `.github/workflows/`. Merging dev in
isn't enough. The queue tries a rebase first, the rebase replays the branch's old commits that edited
`ci.yml`, and on a workflow refusal the queue evicts without trying a merge (around line 1380).

There's one piece of evidence on how GitHub treats merges. Since 2026-12-14 the queue merged dev into
26 branches whose own diff touched no workflow file, and all 26 succeeded. But the queue never tries a
merge for a branch whose commits touch workflows, so how GitHub would treat one is unknown. This design
doesn't depend on it.

`Helper_Scripts/ci/port_shard_edits.py <branch>` works on a local checkout:

1. Using the old schema, it compares `ci.yml` at the branch's merge base with dev against `ci.yml` at
   the branch head, and computes the added and removed path arguments per job and shard.
2. It rebases the branch onto dev. Where a commit's `ci.yml` change is only path arguments, it takes
   dev's `ci.yml`, and commits left empty are dropped. Then one final commit applies the computed
   changes to the data file:
   - an argument added to a shard in every job that runs it goes into `paths`;
   - removals work the same way;
   - changes dev already contains are skipped.
3. Writes to the data file are line-based edits that keep its comments and order. It never
   round-trips the file through PyYAML.
4. It stops, restores the branch exactly as it was, and reports the case as manual when it finds:
   - a `ci.yml` change outside path arguments;
   - a new, removed or renamed row;
   - an argument added to only some of a shard's jobs (writing `paths_by_job` would copy the whole
     list into a permanent override, so a person decides);
   - an edit to a row dev has since removed;
   - a conflict in any other file;
   - a merge base that is already after the cutover;
   - a coverage-guard failure on the result.
5. On success it prints the force-with-lease push command for the branch owner, and pushes nothing
   itself.

**Who ports.** Each branch's owner ports their own PRs. That's normally the session that opened it,
and for mine, me. This document doesn't plan pushes to other sessions' branches. The `AGENTS.md` line
below tells authors to:

- port when they next touch an affected branch, or as soon as the cutover lands for an armed one;
- push with `--force-with-lease`;
- for many armed PRs, port a few at a time, nearest the front first, because every push re-runs
  dev-PR CI on the 40-job pool that tldw_server shares with tldw_chatbook.

A PR that isn't ported is evicted as `conflict` at the front, as conflicting PRs are today, and its
owner ports it then.

### Instructions for authors

- `AGENTS.md` gains one line saying:
  - a new test file goes in a shard in `tldw_Server_API/tests/full_suite_shards.yml`, never in
    `ci.yml`;
  - a branch that still edits shard paths in `ci.yml` is ported with
    `Helper_Scripts/ci/port_shard_edits.py` and pushed with `--force-with-lease`, armed or not.
- Point the guard's failure message, the baseline and ignore headers and
  `Docs/Development/CI-Speedups.md` at the data file, and update the comment in the `shard-coverage`
  job.
- If a changed doc is mirrored under `Docs/Published`, refresh the mirror in the same PR.

## ADR check

ADR required: no. Governing ADRs:
- `Docs/ADR/096-tiered-development-and-release-ci.md`: the tiers and the full suite stay as they are.
- `Docs/ADR/106-dev-pr-sanity-only.md`: dev-PR CI gains nothing.
- `Docs/ADR/111-merge-queue-batching.md`: the queue is unchanged.

This moves where shard selections are stored, without changing which tests run, when, or what gates a
merge. (My call; the owner may want an ADR for the new `AGENTS.md` contributor rule.)

## Decided

- Approach 1, YAML, and the `paths_by_job` exception: my calls, since the owner handed me the how.
- The data file under `tldw_Server_API/tests/`, and every new check outside dev-PR CI: from the owner's
  fast-lane rule.
- Generate the cutover with a script, re-run it just before the PR reaches the front, and port open PRs
  with a script: owner requirement, with the mechanics my call.
- Two PRs, tooling first: my call, following the outside review.
- Owners port their own branches, and the script pushes nothing: my reading of the owner's "No" on
  2026-12-21 to pushing to other sessions' PRs.
- Not adopted from the outside review: running `validate` in the contract lane on every dev PR. It
  would add to dev-PR CI, against the owner's rule. The local gate and the nightly cover it instead.

## Left to the builder

- The exact line-based mechanics of `migrate` and of the port script's data-file edits, and which
  `ci.yml` comments describe selections and which describe run settings.
- How the contract-test sites call `merged_matrix`, through a shared helper or a direct import.

## Open for the owner

- `AGENTS.md` would tell every session to port an armed PR by rewriting it and pushing with
  `--force-with-lease`. Standing rules forbid rebasing or force-pushing an armed PR without the
  owner's OK, so this needs a yes. Without it, armed PRs that edit `ci.yml` are each evicted once as
  `conflict` and ported after.
