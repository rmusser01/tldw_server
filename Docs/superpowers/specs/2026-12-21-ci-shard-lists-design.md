# Full-suite shard test lists out of ci.yml

Status: draft for owner review (2026-12-21). Nothing is built until the owner approves this document.

## Why

The dev merge queue (ADR-111, `Helper_Scripts/ci/merge_queue.py`) brings the front PR up to date with
the Actions token. GitHub refuses that token any push that changes a file under `.github/workflows/`,
so a PR whose diff edits a workflow file is evicted with the slug `workflows` whenever it reaches the
front behind dev. Dev moves with every merge, so in practice every such PR is evicted, re-armed at the
back, and waits a full queue cycle again.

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

Success: a PR that adds, moves or removes test files within existing shards does not touch
`.github/workflows/`, and the queue updates it like any other PR. Secondary: one edit per test file
instead of up to three.

## Goals

- Shard test selections live in a file outside `.github/workflows/`. `ci.yml` keeps which shards each
  job runs and how they run.
- Every job runs exactly the same tests in the same shards before and after the move, proved
  mechanically.
- The coverage guard and the CI contract tests read the new file and keep their current assertions.
- The open PRs that edit shard paths in `ci.yml` are ported by a script, not by hand.

## Non-goals

- Rebalancing shards, renaming them, or changing how many there are.
- Catch-all or auto-discovered shards.
- Making the coverage guard a required check, or running it on dev PRs.
- Changing `merge_queue.py`, its eviction rules, or batching.
- Moving other shard-specific `ci.yml` content (the `if:` and `install-ffmpeg` expressions that test
  `matrix.shard.name`).

## Anti-goals

These count as failure even if everything else works:

- A shard that runs nothing, or runs the whole suite, because a lookup missed. An empty `$TEST_PATHS`
  makes pytest fall back to its configured test paths, which would run everything in one 60-minute
  shard.
- A shard row in `ci.yml` with no selection, or a selection in the data file that no job runs, while
  the coverage guard stays green.
- A move PR edited by hand that is stale when it lands and silently drops a selection dev added in the
  meantime.

## How it works today

| Job (`jobs.<id>`) | Shards | Runs for |
|---|---|---|
| `full-suite-linux-312-shards` | 222 | nightly and release tiers |
| `full-suite-linux-313-shards` | 221 | release |
| `full-suite-macos-312-shards` | 196 | release |
| `full-suite-windows-312-shards` | 196 | release |
| `full-suite-os-313-release-shards` (`os: [macos-latest]`) | 196 | release |
| `full-suite-windows-313-release-shards` (`os: [windows-latest]`) | 196 | release |

The "runs for" column comes from each job's `if:` (`ci.yml` around lines 592 and 2472). None of these
jobs runs on dev PRs.

- **Anchors.** The four non-Linux jobs share their rows through the YAML anchor `shard: &native_os_shards`
  (`ci.yml` around line 4156, aliased at 5603, 5814 and 5995). Four `paths` blocks are anchors that
  other rows alias:
  - `&chacha_content_persona_paths`
  - `&media_ingestion_new_unit_core_paths`
  - `&product_evaluations_core_paths`
  - `&platform_services_core_paths`

  They're defined around lines 1040, 1463, 1770 and 2006.

- **Rows.** Each matrix row has `name` and `paths`. `paths` is a folded string of pytest arguments,
  including `--ignore-glob=` and `--deselect=` options. On `linux-312` only, some rows also carry
  `postgres_image` (3 rows), `pgvector_required` (3) and `tz` (1).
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
- **Consumers of `matrix.shard.paths` in `ci.yml`.**
  - `TEST_PATHS: ${{ matrix.shard.paths }}` feeds five "Run shard tests" steps. All are `shell: bash`
    and expand `$TEST_PATHS` unquoted. That means bash word-splits the value and expands globs, such as
    `tests/Sync/test_sync_v2_personal_context_*.py`, before pytest sees them.
  - `fetch-depth: ${{ contains(matrix.shard.paths, 'tldw_Server_API/tests/Docs') && '0' || '1' }}` in
    the two Linux jobs. Only `gap-verified-9` selects `tests/Docs`.
- **Readers of the parsed matrix `paths`.**
  - `Helper_Scripts/ci/check_shard_coverage.py` takes the union over every job's rows.
  - `tests/CI/test_required_workflow_contracts.py` has about ten partition tests, for example
    `test_db_management_partitions_cover_each_file_once` and
    `test_gap5_partitions_preserve_workload_pgvector_and_admission`.
  - `tests/CI/test_server_ci_tiers.py` (around line 53).
  - `tests/CI/test_admin_ui_vitest_ratchet_workflow.py` (around line 471).
  - `tests/Notes_Graph/integration/test_semantic_vectors_pg.py` (around line 665).
  - `tests/CI/test_license_first_workflow_contracts.py` pins the `fetch-depth` expression (around line
    1412).
  - `tests/CI/test_native_pytest_diagnostics.py` checks for `$TEST_PATHS` in the run script (around
    line 168).
- **Where the guard runs.** Only in the `shard-coverage` job of `ci.yml`. That workflow triggers on PRs
  to `main`, on `workflow_dispatch` (nightly) and on `workflow_call` from `publish-docker.yml` and
  `publish-pypi.yml`. In each case the workflow file and the checkout come from the same commit, so
  `ci.yml` and a data file would always be read at the same version.
- **Cost of the pre-commit lane.** `pre-commit.yml` runs four CI contract test files when `.github/`,
  `Helper_Scripts/ci/` or `tests/CI/` change. Today a `ci.yml` path edit triggers it. A data file under
  `Helper_Scripts/ci/` triggers it in the same way, so there's no new cost.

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

### The data file: `Helper_Scripts/ci/full_suite_shards.yml`

It sits next to the guard's other inputs (`shard_coverage_ignore.txt`, `shard_coverage_baseline.txt`).
It's YAML because the selections need comments, and PyYAML is already a core dependency (`pyproject.toml`).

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

- There's one entry per shard name. `paths` is a list.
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
  `tz`), and lose `paths`.
- **Full history.** `gap-verified-9` gets `full_history: true` in both Linux jobs. Both `fetch-depth`
  expressions become `${{ matrix.shard.full_history && '0' || '1' }}`, and the guard enforces the key
  (below).
- **Resolving the paths.** The five "Run shard tests" steps resolve their arguments before running
  pytest. They use the runner's `GITHUB_JOB` variable, the job id. `${{ github.job }}` would be empty
  in a job-level `env`.

  ```bash
  TEST_PATHS="$(python Helper_Scripts/ci/full_suite_shards.py paths --job "$GITHUB_JOB" --shard "$SHARD_NAME")"
  ```

  The resolver prints the arguments separated by spaces. The step keeps today's unquoted `$TEST_PATHS`
  expansion so that word splitting and glob expansion behave exactly as before. The `TEST_PATHS` job
  env line goes away.
- **Failing loudly.** The resolver exits non-zero with a message naming the job and shard when the
  job id is not one the data file lists, the shard is unknown, or the shard resolves to no arguments.
  The step then fails before pytest starts. Rejecting unknown job ids matters: an empty or wrong job
  id would otherwise quietly skip `paths_by_job`, shrinking `platform-acp` on `linux-312` to three
  files.
- **Anchors.** The `&native_os_shards` row anchor stays; its rows just lose `paths`. The four `paths`
  anchors and their aliases go away with the lists.
- **Unchanged.** The `media-legacy-free` step, which hard-codes its paths, stays as it is.

### `Helper_Scripts/ci/full_suite_shards.py`

The file uses only the standard library and PyYAML. It has:

- `load(path)`, which reads and checks `version`.
- `shard_paths(data, job, name) -> list[str]`.
- `merged_matrix(ci_doc, data, job) -> list[dict]`, which returns the job's `ci.yml` rows with `paths`
  filled in as a space-joined string, the shape the rows have today. The guard and the contract tests
  read rows through this, so their assertions don't change.
- `validate(ci_doc, data) -> list[str]`, which reports these problems:
  1. a full-suite row in `ci.yml` with no selection;
  2. a data-file shard, or a `paths_by_job` job key, that no full-suite row uses, or a `jobs` list
     that differs from the full-suite jobs in `ci.yml`;
  3. a selection that resolves to no arguments;
  4. a shard that selects `tldw_Server_API/tests/Docs` without `full_history: true` in every job that
     runs it;
  5. a full-suite row in `ci.yml` that still has a `paths` key.
- A CLI with `paths --job --shard` (used by the run steps) and `validate`.

### Coverage guard

- `check_shard_coverage.py` builds its patterns from `merged_matrix` over all full-suite jobs, with
  the same union semantics as today. It also runs `validate` and fails on any problem it reports.
- It keeps `--ci-file` and adds `--shards-file`, defaulting to the new file.
- For an uncovered test file, it tells the author to add the file to a shard in
  `Helper_Scripts/ci/full_suite_shards.yml`.
- The `shard-coverage` job in `ci.yml` is unchanged apart from the guard's new inputs.

### CI contract tests

- Every test that reads `matrix.shard[...]["paths"]` switches to `merged_matrix`, so its assertions
  stay as they are. The sites are listed under "How it works today".
- `test_license_first_workflow_contracts.py` pins the new `fetch-depth` expression and gains two
  assertions:
  - no full-suite row in `ci.yml` has `paths`;
  - each "Run shard tests" step calls the resolver before pytest.

  This file is in the pre-commit lane, so a dev PR that adds a `paths` list back to `ci.yml` fails on
  dev, even though the guard itself doesn't run there.
- New unit tests for the module:
  - an unknown shard fails;
  - an unknown or empty job id fails;
  - an empty selection fails;
  - `paths_by_job` overrides `paths`;
  - each `validate` rule triggers on a small fixture.

### Proving equivalence

The move PR carries a test, or a script run recorded in its body. For every full-suite job and every
shard, the old `ci.yml`'s `paths.split()` must equal the resolver's output for the same job and shard,
in order, after dropping repeated arguments. `ai-chunking-templates` is compared as a set on the jobs
whose order differs. The test also checks that:

- the rows without `paths` are unchanged;
- each job has the same shard count;
- `check_shard_coverage.py` reports the same result before and after.

The first nightly after landing is the live check for `linux-312`. The other five jobs run only for
the release tier, so the next release run is their first live check. The step is bash on every
platform, the resolver is plain Python, and a lookup failure stops the shard rather than letting it
run the wrong tests. The risk is low, but the move PR says so.

### Producing the move

The move is generated, not hand-edited. The module gets a one-time `migrate` command that:

- reads the current `ci.yml`;
- writes the data file;
- removes the `paths` blocks from the rows;
- adds `full_history`.

It's line-based, because PyYAML drops comments. It has to remove each `paths` anchor together with its
aliases, or the YAML breaks. The step edits and the new tests are an ordinary hand-written patch on
top.

`ci.yml` keeps changing on dev while the PR waits. So right before the PR reaches the front of the
queue, the builder re-runs `migrate` on the latest dev in a fresh dev merge, re-runs the equivalence
test, and pushes. That's the owner's 2026-12-21 rule for armed PRs that edit `ci.yml`.

### Porting open PRs

When the move lands, every open PR that edits shard paths in `ci.yml` conflicts with dev. The armed
ones would then be evicted as `conflict` instead of `workflows`, so they gain nothing until they're
ported. The queue evicts a DIRTY PR when it reaches the front (`merge_queue.py` around line 293).

`Helper_Scripts/ci/port_shard_edits.py <branch>` does the porting:

1. Using the old schema, it compares `ci.yml` at the branch's merge base with dev against `ci.yml` at
   the branch head, and computes the added and removed path arguments per job and shard. It also
   detects new, removed or renamed rows, and any `ci.yml` change outside `paths`.
2. On the branch with dev merged in (dev's `ci.yml` taken whole), it applies those changes to the data
   file:
   - an argument added to a shard in every job that runs it goes into `paths`;
   - one added in only some of those jobs goes into `paths_by_job`, and the script reports it, since
     it's usually a slip;
   - removals work the same way;
   - changes dev already contains are skipped.
3. Anything else is reported as manual, and the branch is left untouched. That covers changes outside
   `paths`, new rows, renamed rows and edits to rows dev has since removed.
4. It runs the coverage guard on the result.

**Why a ported PR stops being evicted.** A ported branch still holds its old commits that edited
`ci.yml`, plus a dev merge. The queue's rebase of a branch with a merge commit fails, so it falls back
to merging dev in (`merge_queue.py` around lines 1353–1401). The question is whether GitHub refuses
that merge when dev has changed a workflow file in the meantime. The queue's own spec and eviction text
say the refusal is about dev changing workflows. Dev's history since 2026-12-14 shows the refusal is
about the branch:

- 26 times, the queue (committer `GitHub`, author `github-actions[bot]`) merged dev into a branch whose
  own diff touched no workflow file, bringing in dev workflow changes. All 26 succeeded.
- It never succeeded in merging dev workflow changes into a branch whose own diff edited a workflow
  file. Those are the `workflows` evictions.

After the port, the branch's `ci.yml` is dev's, so its own diff touches no workflow file and later
queue updates go through like the 26.

The script needs the owner's token, because the port merge itself changes `ci.yml` relative to the
branch's old tip. That's the push the Actions token is refused. So the port runs from a local session,
not from a workflow.

**Rolling port in queue order (my call).** The builder ports armed PRs in arm order, keeping roughly
the next 15 positions ahead of the queue's front ported, and checks every 30 minutes. For each one:

1. merge `origin/dev`;
2. run the port script and the guard;
3. commit;
4. push without force.

Here's why the port runs just ahead of the front rather than all at once:

- **Runner pool.** Every push re-runs dev-PR CI. Pushing 119 at once is on the order of 1,000 or more
  jobs on the 40-job pool that tldw_server shares with tldw_chatbook, enough to starve the queue
  itself. At the queue's pace, three or four PRs an hour, the load disappears into normal traffic.
- **No extra CI run.** A PR ported just before its turn costs one extra CI run, the same as today's
  rule of merging dev into armed `ci.yml` PRs near the front.
- **No pause needed.** The move PR lands whenever the queue merges it. So the port script is built and
  tested before then, the builder watches for the merge, and the first pass starts at once. The
  serial queue takes 20–60 minutes per PR, so the front isn't reached unported and the queue doesn't
  need to be paused.

More details:

- **Arm order.** Pushing doesn't change a PR's arm time.
- **Idempotent.** If the PR's owner later force-pushes its old `ci.yml` edits back, the next pass
  ports it again.
- **Manual cases.** PRs the script marks manual get one comment saying what to move, and stay in the
  list.
- **After the armed PRs.** Open, unarmed, non-draft PRs get the same port at the same pace. Drafts get
  a comment pointing to the port script.
- **The list.** It's rebuilt on every pass, not taken from this document. A PR is on it if its diff
  touches `ci.yml` at all, paging past GitHub's 100-file limit.

### Instructions for authors

- `AGENTS.md` says nothing about shards today, and neither does the PR template. Add one line to
  `AGENTS.md`:
  - a new test file goes in a shard in `Helper_Scripts/ci/full_suite_shards.yml`, never in `ci.yml`;
  - a branch that still edits shard paths in `ci.yml` is fixed with `port_shard_edits.py`.
- Point the guard's failure message (`check_shard_coverage.py` around line 197), the baseline file's
  header and `Docs/Development/CI-Speedups.md` at the data file, and update the comment in the
  `shard-coverage` job.
- If a changed doc is mirrored under `Docs/Published`, refresh the mirror in the same PR.

## Decided

- Approach 1, the data-file location, YAML, and the `paths_by_job` exception: my calls, since the owner
  handed me the how.
- Generate the move with a script, re-run it just before the PR reaches the front, and port open PRs
  with a script: owner requirement, with the mechanics my call.
- The rolling port in queue order, instead of one sweep, and no queue pause: my call, for the reasons
  above.

## Left to the builder

- The exact line-based `migrate` mechanics, and which `ci.yml` comments describe selections and which
  describe run settings.
- Whether the equivalence check stays as a permanent test or runs once with its output in the PR body.
- How the contract-test sites call `merged_matrix`, through a shared fixture or a direct import.
- How the rolling port is driven (a session loop or a monitor), and the exact lead and interval.
- The commit and PR split: the module, guard and tests can land before the move as dormant code, or
  together with it.

## Open for the owner

- The rolling port pushes a port commit (a dev merge plus the moved selections) to other sessions'
  open PRs, armed ones included. Standing rules allow only a tested dev merge into an armed PR, so this
  needs the owner's yes.
