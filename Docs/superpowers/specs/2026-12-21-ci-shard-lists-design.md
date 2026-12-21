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
  Six jobs share most shards, so one new test file is often two to six identical edits.

The owner asked (2026-12-21) for a written spec, independently reviewed and brought back before
anything is built, for moving those lists into a data file that `ci.yml` reads, including how the open
PRs that edit them get migrated. The owner left the approach to me.

Success: a PR that adds, moves or removes test files within existing shards does not touch
`.github/workflows/`, and the queue updates it like any other PR. Secondary: one edit per test file
instead of up to six.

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
| `full-suite-linux-313-shards` | 221 | nightly and release |
| `full-suite-macos-312-shards` | 196 | release |
| `full-suite-windows-312-shards` | 196 | release |
| `full-suite-os-313-release-shards` (`os: [macos-latest]`) | 196 | release |
| `full-suite-windows-313-release-shards` (`os: [windows-latest]`) | 196 | release |

The "runs for" column comes from each job's `if:` and should be checked by the builder. None of these
jobs runs on dev PRs.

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
  and three named files in the other five jobs. Four more names (`ai-chunking-templates`,
  `chat-character-legacy-core`, `chat-character-unit-core`, `platform-services-startup`) hold the same
  set of arguments in every job but not the same list, so their order or duplicates differ.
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
   - It's one edit per file instead of up to six.
   - Only adding or removing a whole shard still edits `ci.yml`, and that's rare.
2. **Matrix generated from the data file.** A planning job reads the file and passes the matrix
   through `fromJSON`. Even new shards need no workflow edit. Rejected: it adds a job hop to every
   full-suite run and hides the shard list from the workflow, all to cover a rare case.
3. **Catch-all directory shards with `--deselect`, no data file.** New files in existing directories
   would be picked up automatically. Rejected: new directories and rebalancing still edit `ci.yml`, the
   six copies remain, and the catch-all shards grow until they hit the 60-minute limit.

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
- For the four shards whose argument order differs between jobs, the move keeps `linux-312`'s order.
  Collection order then changes on the other jobs for those four shards and nothing else. The move PR
  lists them. (My call: no pytest ordering contract is known for them, and `paths_by_job` for an order
  difference would keep duplication alive.)
- Comments in `ci.yml` that explain what a shard selects move to its entry in the data file. Comments
  that explain run settings stay in `ci.yml`.

### `ci.yml`

- **Rows.** Matrix rows keep `name` and their run settings (`postgres_image`, `pgvector_required`,
  `tz`), and lose `paths`.
- **Full history.** `gap-verified-9` gets `full_history: true` in both Linux jobs. Both `fetch-depth`
  expressions become `${{ matrix.shard.full_history && '0' || '1' }}`, and the guard enforces the key
  (below).
- **Resolving the paths.** The five "Run shard tests" steps resolve their arguments before running
  pytest, with `SHARD_JOB: ${{ github.job }}` added to the job's `env`:

  ```bash
  TEST_PATHS="$(python Helper_Scripts/ci/full_suite_shards.py paths --job "$SHARD_JOB" --shard "$SHARD_NAME")"
  ```

  The resolver prints the arguments separated by spaces. The step keeps today's unquoted `$TEST_PATHS`
  expansion so that word splitting and glob expansion behave exactly as before. The `TEST_PATHS` job
  env line goes away.
- **Failing loudly.** The resolver exits non-zero with a message naming the job and shard when the
  shard is unknown or resolves to no arguments. The step then fails before pytest starts.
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
  2. a data-file shard, or a `paths_by_job` job key, that no full-suite row uses;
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
  - an empty selection fails;
  - `paths_by_job` overrides `paths`;
  - each `validate` rule triggers on a small fixture.

### Proving equivalence

The move PR carries a test, or a script run recorded in its body. For every full-suite job and every
shard, the old `ci.yml`'s `paths.split()` must equal the resolver's output for the same job and shard,
in order. The four shards whose order differs are compared as sets and listed. The test also checks
that:

- the rows without `paths` are unchanged;
- each job has the same shard count;
- `check_shard_coverage.py` reports the same result before and after.

The first nightly after landing is the live check for the Linux jobs. The macOS and Windows jobs run
only for the release tier, so the next release run is their first live check. The step is bash on
every platform and the resolver is plain Python, so the risk is low, but the move PR says so.

### Producing the move

The move is generated, not hand-edited. The module gets a one-time `migrate` command that:

- reads the current `ci.yml`;
- writes the data file;
- removes the `paths` blocks from the rows;
- adds `full_history`.

It's line-based, because PyYAML drops comments. The step edits and the new tests are an ordinary
hand-written patch on top.

`ci.yml` keeps changing on dev while the PR waits. So right before the PR reaches the front of the
queue, the builder re-runs `migrate` on the latest dev in a fresh dev merge, re-runs the equivalence
test, and pushes. That's the owner's 2026-12-21 rule for armed PRs that edit `ci.yml`.

### Porting open PRs

When the move lands, every open PR that edits shard paths in `ci.yml` conflicts with dev. The armed
ones would then be evicted as `conflict` instead of `workflows`, so they gain nothing until they're
ported.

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

**The sweep.** Right after the move lands, the builder runs the port on each open dev PR whose only
`ci.yml` changes are path arguments. For each one:

1. merge `origin/dev`;
2. run the port script and the guard;
3. commit;
4. push without force.

A merge push keeps the queue's merge-update fallback working, and pushing doesn't change a PR's arm
time. Each manual PR gets one comment saying what to move. The sweep's list is rebuilt at run time and
isn't trusted from this document: count PRs whose diff touches `ci.yml` at all, paging past the
100-file limit.

### Instructions for authors

- Update the guidance that tells authors to add new tests to `ci.yml` shards, so it points to the
  data file. That covers `AGENTS.md`, any docs that say it, and the PR template if it mentions it.
- Update the comment in the `shard-coverage` job the same way.
- If a doc is mirrored under `Docs/Published`, refresh the mirror in the same PR.

## Decided

- Approach 1, the data-file location, YAML, and the `paths_by_job` exception: my calls, since the owner
  handed me the how.
- Generate the move with a script, re-run it just before the PR reaches the front, and port open PRs
  with a script: owner requirement, with the mechanics my call.

## Left to the builder

- The exact line-based `migrate` mechanics, and which `ci.yml` comments describe selections and which
  describe run settings.
- Whether the equivalence check stays as a permanent test or runs once with its output in the PR body.
- How the contract-test sites call `merged_matrix`, through a shared fixture or a direct import.
- Confirming the "runs for" tier of each job.
- The commit and PR split: the module, guard and tests can land before the move as dormant code, or
  together with it.

## Open for the owner

- The sweep pushes a port commit (a dev merge plus the moved selections) to other sessions' open PRs,
  armed ones included. Standing rules allow only a tested dev merge into an armed PR, so this needs the
  owner's yes.
