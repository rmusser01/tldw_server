# Full-suite shard lists out of ci.yml: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the full-suite shards' pytest path lists out of `.github/workflows/ci.yml` into
`tldw_Server_API/tests/full_suite_shards.yml`. PRs that add tests then stop editing a workflow file and
stop being evicted by the merge queue.

**Architecture:**
- **Resolver.** A stdlib + PyYAML module, `Helper_Scripts/ci/full_suite_shards.py`, holds the data
  model. It can:
  - load the data file;
  - resolve a shard's arguments for a job (`full_suite_shards.py paths`, which `ci.yml` calls);
  - merge the paths back into the parsed workflow, so the existing readers keep their assertions;
  - validate the data file against `ci.yml`;
  - generate the cutover (`migrate`), with an equivalence check.
- **Port script.** `Helper_Scripts/ci/port_shard_edits.py` ports an open branch's old-schema `ci.yml`
  path edits into the data file, producing a linear branch.
- **Order of work.** Everything lands in one PR. The tooling comes first; it stays dormant while
  `ci.yml` still has `paths`. The last commit is the generated cutover.

**Tech Stack:** Python 3.12, PyYAML, pytest, git ≥ 2.38 (`merge-tree --write-tree`), GitHub Actions
bash steps.

**Spec:** `Docs/superpowers/specs/2026-12-21-ci-shard-lists-design.md`

## Global Constraints

- **Nothing new in dev-PR CI.** No new job or step. No new assertions in the four contract-lane files
  that `pre-commit.yml` runs:
  - `tests/CI/test_license_first_workflow_contracts.py`
  - `tests/CI/test_merge_queue_gate_workflows.py`
  - `tests/CI/test_required_checks_workflow.py`
  - `tests/CI/test_merge_queue_single_gate.py`

  The only edit allowed there is the existing `fetch-depth` assertion in
  `test_license_first_workflow_contracts.py`, which must change.
- **`AGENTS.md` is not touched.**
- **Paths:**
  - data file `tldw_Server_API/tests/full_suite_shards.yml`;
  - module `Helper_Scripts/ci/full_suite_shards.py`;
  - port script `Helper_Scripts/ci/port_shard_edits.py`;
  - new tests `tldw_Server_API/tests/CI/test_full_suite_shards.py` and
    `tldw_Server_API/tests/CI/test_port_shard_edits.py`. Shard `gap-verified-12` already selects all of
    `tests/CI`, so they need no shard edit.
- **Dependencies.** Standard library and PyYAML only, nothing new.
- **Imports.** `full_suite_shards.py` imports only the standard library and `yaml`, because `ci.yml`
  runs it by path. `check_shard_coverage.py` and `port_shard_edits.py` are also run by path. They
  import it as `from Helper_Scripts.ci import full_suite_shards`, after putting the repo root
  (`Path(__file__).resolve().parents[2]`) on `sys.path` when it's missing, as
  `Helper_Scripts/ci/route_auth_ratchet.py` does (around line 203).
- **One PR.** It deviates from the spec's two-PR split. The spec's second PR would be generated on dev
  after the first lands, so the split costs a second full queue wait (about five days at today's
  pace) and buys no safety: the cutover needs the same refresh rule either way (Task 7). The cutover is
  still the last, generated commit. The owner was told on 2026-12-21.
- **Job id in the run step.** The resolver gets the job id from a literal `SHARD_JOB` env value, not
  `$GITHUB_JOB`. Releases run `ci.yml` through `workflow_call` from `publish-docker.yml` and
  `publish-pypi.yml` (the `qualify:` job), and whether `GITHUB_JOB` is then the called job's id is
  unverified. A wrong id would fail every release shard.
- **Bandit.** The port script's `subprocess` use needs the repo's annotation form, for example
  `import subprocess  # nosec B404 - runs git only, with fixed argument lists`, or the local gate's
  blocking bandit phase fails.
- **Running pytest.** Always under the disk guard, from the worktree root:
  `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/pt-shards" -- env PYTHONPATH=. /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -q -p no:cacheprovider --basetemp="$TMPDIR/pt-shards" <targets>`.
  If the guard refuses (below 100 GiB free), stop and report. Never run unguarded.
- **Commits.**
  - Never use `--no-verify`.
  - Every `# noqa` needs a code and a reason (`# noqa: F401 -- reason`).
  - End each message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Never use bare `git stash`.
- **Branch.** `ci/full-suite-shards`, from `origin/dev`, in the worktree
  `/Users/macbook-dev/Documents/GitHub/tldw_server/.claude/worktrees/pr-burndown`. The spec and this
  plan come along as its first commits.

## Review Focus

1. **A repeated shard key in the data file.** PyYAML silently keeps the last one, which would drop
   tests. `load_text` must reject it (Task 1).
2. **YAML 1.1 boolean-looking keys** (`on:`, `no:`, `yes:`) parse as booleans, not shard names. They
   must be rejected (Task 1).
3. **Porting a branch that holds a dev merge with a hand-resolved conflict.** The replay drops merge
   commits, so the port must match the `git merge-tree` result outside `ci.yml` and the data file, or
   report manual. It must never report ported with different content (Task 5).
4. **A commit that only touched `ci.yml`** must vanish from the port, not leave an empty commit
   (Task 5).
5. **A data file with CRLF line endings.** The line-based editor must keep each line's ending and its
   comments (Task 5).

---

### Task 1: Loader and resolver

**Files:**
- Create: `Helper_Scripts/ci/full_suite_shards.py`
- Test: `tldw_Server_API/tests/CI/test_full_suite_shards.py`

**Interfaces:**
- Produces:
  - `DEFAULT_SHARDS_FILE = "tldw_Server_API/tests/full_suite_shards.yml"`;
  - `DEFAULT_CI_FILE = ".github/workflows/ci.yml"`;
  - `class ShardsError(ValueError)`;
  - `load_text(text: str) -> dict`, `load(path: Path) -> dict`;
  - `shard_paths(data: dict, job: str, shard: str) -> list[str]`;
  - `main(argv: list[str] | None = None) -> int`, with subcommand `paths --job J --shard S [--shards-file F]`.
- Data shape:

  ```python
  {"version": 1, "jobs": [str, ...], "shards": {name: {"paths": [str, ...], "paths_by_job": {job: [str, ...]}}}}
  ```

  `paths_by_job` is optional.

- [ ] **Step 1: Write the failing tests**

  Use one shared fixture string, `DATA`. It has version 1, two jobs (`job-a`, `job-b`), shard `s1`
  with `paths: [x, y]`, and shard `acp` with `paths: [f1, f2]` and `paths_by_job: {job-a: [dir]}`.

  ```python
  def test_paths_by_job_replaces_paths():
      data = load_text(DATA)
      assert shard_paths(data, "job-a", "acp") == ["dir"]
      assert shard_paths(data, "job-b", "acp") == ["f1", "f2"]

  @pytest.mark.parametrize("job,shard", [("", "s1"), ("job-z", "s1"), ("job-a", "nope")])
  def test_lookup_failures_name_job_and_shard(job, shard):
      with pytest.raises(ShardsError, match=re.escape(f"{job}/{shard}")):
          shard_paths(load_text(DATA), job, shard)

  def test_empty_selection_fails():  # s1 with paths: []
  def test_load_rejects_repeated_shard_key():  # "s1" twice -> ShardsError matching "s1"
  def test_load_rejects_boolean_key():  # a shard key "on:" -> ShardsError
  def test_load_rejects_unknown_version():  # version: 2 -> ShardsError

  def test_cli_writes_lf_only_bytes_even_on_crlf_stdout(tmp_path, monkeypatch):
      (tmp_path / "s.yml").write_text(DATA)
      raw = io.BytesIO()
      monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, newline="\r\n"))
      assert main(["paths", "--job", "job-b", "--shard", "s1", "--shards-file", str(tmp_path / "s.yml")]) == 0
      sys.stdout.flush()
      assert raw.getvalue() == b"x y\n"

  def test_cli_failure_exits_2_with_nothing_on_stdout(tmp_path, capsys):  # unknown shard; "job-b/nope" in stderr
  ```

- [ ] **Step 2: Run them and see them fail** with `ModuleNotFoundError: Helper_Scripts.ci.full_suite_shards`.

- [ ] **Step 3: Implement.**
  - `load_text` uses a `yaml.SafeLoader` subclass whose `construct_mapping` raises `ShardsError` on a
    repeated key or a non-`str` key, for every mapping.
  - `shard_paths` raises `ShardsError(f"{job}/{shard}: ...")` when the job isn't in `data["jobs"]`,
    the shard is unknown, or the resolved list is empty.
  - The CLI `paths` writes `(" ".join(args) + "\n").encode()` to `sys.stdout.buffer`. On
    `ShardsError` it prints to stderr and returns 2.
  - The module has a `if __name__ == "__main__": raise SystemExit(main())` entry point.

- [ ] **Step 4: Run the tests again.** All of Task 1 passes.

- [ ] **Step 5: Commit** "Add the full-suite shard data loader and resolver".

### Task 2: Merged workflow and validation

**Files:**
- Modify: `Helper_Scripts/ci/full_suite_shards.py`
- Test: `tldw_Server_API/tests/CI/test_full_suite_shards.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `full_suite_jobs(ci_doc: dict) -> list[str]`: the ids of jobs whose `strategy.matrix` has a `shard`
    key, in file order.
  - `merged_workflow(ci_doc: dict, data: dict | None) -> dict`: a `copy.deepcopy` of `ci_doc`. Each
    full-suite row without `paths` gets `paths = " ".join(shard_paths(...))`. Rows that already have
    `paths` are left alone, and `data=None` returns the copy unchanged.
  - `load_ci_workflow(repo_root: Path) -> dict`: parses `DEFAULT_CI_FILE` and returns
    `merged_workflow(doc, load(...) if the data file exists else None)`.
  - `validate(ci_doc: dict, data: dict) -> list[str]`.
  - CLI `validate [--ci-file] [--shards-file]`, returning 1 if there are problems.

- [ ] **Step 1: Write the failing tests.**
  - Build `CI` in the test as a dict. It has two full-suite jobs whose rows are the same list object,
    as a YAML anchor would make them. Job `job-a`'s checkout step uses
    `fetch-depth: ${{ matrix.shard.full_history == true && '0' || '1' }}`; `job-b` has no
    `fetch-depth`.
  - `test_validate_accepts_clean_fixture`: `validate(CI, DATA) == []`.
  - `test_validate_reports` is parametrized as (mutation, expected substring), one case per rule:

    | Rule | Mutation | Expected substring |
    |---|---|---|
    | 1 | a `ci.yml` row named `ghost` | `"ghost: no selection"` |
    | 2 | shard `unused` in the data file | `"unused: not run by any job"` |
    | 2 | `paths_by_job` key `job-z` | `"job-z: not a full-suite job"` |
    | 2 | `jobs` missing `job-b` | `"jobs list"` |
    | 4 | an item `123` | `"not a string"` |
    | 4 | an item `"a b"` | `"whitespace"` |
    | 4 | a repeated item | `"repeated"` |
    | 5 | shard key `pahts` | `"unknown key"` |
    | 5 | top-level key `extra` | `"unknown key"` |
    | 6 | `full_history: "true"` | `"must be true or false"` |
    | 7 | `tldw_Server_API/tests/Docs` in `s1` without `full_history` | `"needs full_history"` |
    | 7 | the same with `full_history: true`, but `s1` also runs in `job-b`, whose checkout ignores it | `"checkout"` |
    | 8 | a row that still has `paths` | `"still has paths"` |
    | 9 | job-b's env `SHARD_JOB` missing, or not naming `job-b` | `"job-b: SHARD_JOB"` |

    Rule 3 (an empty selection) is already pinned by Task 1.
  - `test_merged_workflow_fills_each_job_independently`: with the shared row list, job-a's `acp` row
    reads `"dir"` and job-b's reads `"f1 f2"`, and the input dict is unchanged.
  - `test_merged_workflow_leaves_rows_that_have_paths`: a row with `paths: "p"` comes out as `"p"`.

- [ ] **Step 2: Run them and see them fail** with `ImportError` on the new names.

- [ ] **Step 3: Implement.**
  - A job "reads `full_history`" when one of its steps has a `uses:` starting with `actions/checkout`
    and a `with.fetch-depth` string containing `matrix.shard.full_history`.
  - Rule 7 applies to a shard when any of its resolved arguments starts with
    `tldw_Server_API/tests/Docs`.
  - Rule 9: each full-suite job's `env.SHARD_JOB` must be its own job id, or an expression containing
    `'<job id>'`. That covers the shared release env, which maps `matrix.os` to the two job ids.
  - Add rule 9 to the spec's list in `validate`'s docstring.

- [ ] **Step 4: Run the tests again.** Tasks 1 and 2 pass.

- [ ] **Step 5: Commit** "Validate the shard data file against ci.yml".

### Task 3: Generate the cutover (`migrate`) with an equivalence check

**Files:**
- Modify: `Helper_Scripts/ci/full_suite_shards.py`
- Test: `tldw_Server_API/tests/CI/test_full_suite_shards.py`
- Test fixture: `tldw_Server_API/tests/CI/fixtures/full_suite_shards_ci.yml`, about 120 lines cut from
  dev's `ci.yml`.

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:
  - `migrate_text(ci_text: str) -> tuple[str, str]`, which returns `(new_ci_text, data_text)`.
  - `equivalence(old_ci_doc: dict, new_ci_doc: dict, data: dict) -> tuple[list[str], list[str]]`,
    which returns `(problems, notes)`.
  - CLI `migrate [--ci-file] [--shards-file]`:
    - it computes both texts and runs `equivalence` and `validate` on them;
    - it prints the notes;
    - if there are problems, it writes nothing and returns 1;
    - otherwise it writes both files and returns 0.

**What `migrate_text` does.** It's line-based so `ci.yml`'s comments survive. It raises `ShardsError`
when an expected text count is wrong. It makes five edits.

1. **Strip the lists.** In each full-suite job's matrix it finds rows (`- name: <n>`) and removes each
   `paths:` key along with its folded block, or a `paths: *alias` line. A row's tokens are
   `" ".join(block).split()`, because one line can hold two paths (`gap-verified-9`).
2. **`full_history`.** Any row with a `tldw_Server_API/tests/Docs` token gets `full_history: true` at
   the row's key indent.
3. **`fetch-depth`.** It replaces
   `${{ contains(matrix.shard.paths, 'tldw_Server_API/tests/Docs') && '0' || '1' }}` with
   `${{ matrix.shard.full_history == true && '0' || '1' }}`. It expects exactly 2.
4. **Env lines.** It replaces each `TEST_PATHS: ${{ matrix.shard.paths }}` line (exactly 5) with
   `SHARD_JOB: <job id>`, the id of the job that owns that `env:` block. The block anchored
   `&release_os_env` (around line 5815) is shared with `*release_os_env` (around line 5996), so its
   value is
   `${{ matrix.os == 'windows-latest' && 'full-suite-windows-313-release-shards' || 'full-suite-os-313-release-shards' }}`.
   It's built from each aliasing job's single `matrix.os` value, and `migrate` raises unless every
   job using the anchor has exactly one `os` value.
5. **Run steps.** Each step whose script contains
   `# TEST_PATHS is a matrix-provided list of pytest path arguments.` (exactly 5) gets these lines at
   the script's indent. They go right after the nearest `mkdir -p "$RESULTS_DIR"` line *before the
   marker, inside the same `run: |` block*. The file has ten such mkdir lines, because each marker step
   is followed by a legacy-free step that starts the same way.

   ```bash
   TEST_PATHS="$(python Helper_Scripts/ci/full_suite_shards.py paths --job "$SHARD_JOB" --shard "$SHARD_NAME")"
   TEST_PATHS="${TEST_PATHS%$'\r'}"
   [ -n "$TEST_PATHS" ] || { echo "::error::no test paths for $SHARD_JOB/$SHARD_NAME"; exit 1; }
   ```

   That marker comment becomes
   `# TEST_PATHS comes from tldw_Server_API/tests/full_suite_shards.yml, resolved above.`

   It also replaces the `shard-coverage` step's comment line
   `# Helper_Scripts/ci/shard_coverage_baseline.txt; shrink it over time.`, keeping it and adding
   `# Shard selections live in tldw_Server_API/tests/full_suite_shards.yml.` after it.

The data text is the spec's header comment, `version: 1`, the `jobs` list in file order, and one entry
per shard name in first-seen order. Every list item sits on its own `      - ` line. For each shard:

- `paths` is chosen by first taking the set of arguments most jobs share, with ties going to the
  first job in file order. The list is then that set in the order of the first job, in file order,
  that has it. That keeps `linux-312`'s order for `ai-chunking-templates`. For `platform-acp` it gives
  `linux-313`'s three files, plus `paths_by_job` for `linux-312`.
- any job whose de-duplicated list is a different set gets a `paths_by_job` entry;
- a job whose list is the same set in a different order gets no entry, only a note
  (`"<job>/<shard>: order differs, using <first job>'s"`).
- A comment block directly above a shard's first-seen row is copied into that shard's data entry, for
  example the notes at `ci.yml` around lines 631 and 1983–1985. It also stays in `ci.yml`.

**What `equivalence` checks.** For every full-suite job and every old row, the old de-duplicated
tokens must equal the new `shard_paths`. If they're the same set in another order, that's a note;
otherwise it's a problem. It also checks, as problems:
- each job's row count is unchanged;
- the whole workflow is otherwise unchanged. Normalize both documents:
  - the old one: drop the full-suite rows' `paths` and the `TEST_PATHS` env entries;
  - the new one: drop `full_history`, the `SHARD_JOB` env entries and the three resolver lines,
    restore the marker comment and the old `fetch-depth` expression, and drop the added
    shard-coverage comment.

  The two must then be equal.

- [ ] **Step 1: Write the failing tests** against the fixture. The fixture includes:
  - two Linux jobs plus a `&native_os_shards` job with an alias job;
  - one `paths: &x` anchor with an alias;
  - the `gap-verified-9` two-path line;
  - a repeated argument;
  - an order difference;
  - a majority/minority split like `platform-acp`;
  - the five step shapes, the env lines and the two `fetch-depth` lines.

  The tests:

  ```python
  def test_migrate_round_trip_is_equivalent():
      new_ci, data_text = migrate_text(FIXTURE)
      new_doc, data = yaml.safe_load(new_ci), load_text(data_text)
      problems, notes = equivalence(yaml.safe_load(FIXTURE), new_doc, data)
      assert problems == [] and notes == ["job-b/order-shard: order differs, using job-a's"]
      assert validate(new_doc, data) == []
      assert "matrix.shard.paths" not in new_ci

  def test_majority_list_becomes_paths():  # acp-like: paths == 3 files, paths_by_job == {"job-a": [dir]}
  def test_run_steps_resolve_before_set_e():  # in every step whose script contains "$TEST_PATHS": the resolver line comes before "set +e" (if present) and before the "$TEST_PATHS" line; parsed workflow has exactly 6 such steps (5 blocks + the alias), raw text has exactly 5
  def test_shard_job_env_names_each_job():  # SHARD_JOB literal per job; the shared release env holds the matrix.os expression; validate rule 9 passes
  def test_migrate_refuses_unexpected_counts():  # fixture minus one fetch-depth line -> ShardsError "fetch-depth: expected 2, found 1"
  def test_migrate_refuses_already_migrated_input():  # migrate_text(new_ci) -> ShardsError "no paths"
  ```

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement `migrate_text`, `equivalence` and the CLI** as described above.

- [ ] **Step 4: Run the tests again.** Tasks 1 to 3 pass.

- [ ] **Step 5: Dry run on the real file.** Run
  `python Helper_Scripts/ci/full_suite_shards.py migrate --ci-file "$TMPDIR/ci-copy.yml" --shards-file "$TMPDIR/shards.yml"`
  on a copy of `.github/workflows/ci.yml`. It passes when the exit code is 0 and the notes are exactly
  `ai-chunking-templates` on the five jobs other than `linux-312`. Fix anything else before going on, and leave the real
  `ci.yml` untouched.

- [ ] **Step 6: Commit** "Generate the shard data file from ci.yml and prove equivalence".

### Task 4: Dormant guard support, local gate, shared loader

**Files:**
- Modify: `Helper_Scripts/ci/check_shard_coverage.py`
- Modify: `Helper_Scripts/ci/run_local_ci.py` (`GUARD_SCRIPTS`, around line 70)
- Modify the loaders (load only; no assertions change):
  - `tldw_Server_API/tests/CI/test_required_workflow_contracts.py` (`_load` when the path is
    `ci.yml`);
  - `tldw_Server_API/tests/CI/test_server_ci_tiers.py` (the `native_shard_jobs` and `_workflow("ci")`
    sources);
  - `tldw_Server_API/tests/CI/test_admin_ui_vitest_ratchet_workflow.py` (around line 465);
  - `tldw_Server_API/tests/Notes_Graph/integration/test_semantic_vectors_pg.py` (around line 660).
- Test: `tldw_Server_API/tests/CI/test_full_suite_shards.py`

**Interfaces:**
- Consumes: `load_ci_workflow`, `merged_workflow`, `validate`, `DEFAULT_SHARDS_FILE`.
- Produces:
  - `check_shard_coverage.py` gains `--shards-file`, defaulting to `DEFAULT_SHARDS_FILE`.
  - When that file exists, the patterns come from `merged_workflow`, every `validate` problem is
    printed, and the exit code is 1.
  - Otherwise behaviour is exactly as today.
  - `extract_shard_paths(ci_text)` keeps its signature. `extract_shard_paths_from_doc(doc: dict) -> set[str]`
    is added and does the work.

- [ ] **Step 1: Write the failing tests.**
  - `test_guard_uses_data_file_when_present` (tmp repo: `ci.yml` rows without `paths`, a data file,
    two test files, one selected): `main([...]) == 1` and the uncovered file is reported. With both
    selected, it's `0`.
  - `test_guard_reports_validation_problems`: data file with an unused shard, `main == 1`, and
    `"unused: not run by any job"` is printed.
  - `test_guard_without_data_file_is_unchanged`: a tmp old-schema repo (rows with `paths`, no data
    file) gives today's result, `0` when covered and `1` with the file named when not.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement the guard change.** Run `validate` before `merged_workflow`, so problems
  print instead of surfacing as a `ShardsError` traceback. Add `"Helper_Scripts/ci/check_shard_coverage.py"` to
  `GUARD_SCRIPTS`. Switch the four loaders to `load_ci_workflow`, or to `merged_workflow` where the
  file is already parsed.

- [ ] **Step 4: Run the tests again.** That's Task 4's tests and the four modified test files in full,
  with no new failures. Then run the local gate,
  `python Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev`. The "repo guards" phase must
  pass. Also run `env -u PYTHONPATH python Helper_Scripts/ci/check_shard_coverage.py` from the repo
  root, the way the `shard-coverage` job and the local gate call it. It must exit 0.

- [ ] **Step 5: Commit** "Read shard selections through one loader and run the coverage guard locally".

### Task 5: Port script

**Files:**
- Create: `Helper_Scripts/ci/port_shard_edits.py`
- Test: `tldw_Server_API/tests/CI/test_port_shard_edits.py`

**Interfaces:**
- Consumes: `migrate_text`, `load_text`, `full_suite_jobs`, the guard's `main`.
- Produces:
  - `Deltas(adds: dict[str, list[str]], removes: dict[str, list[str]], manual: list[str])`, a
    dataclass;
  - `path_deltas(base_ci_doc: dict, head_ci_doc: dict) -> Deltas`;
  - `edit_data_text(text: str, deltas: Deltas) -> str`;
  - `port(repo: Path, branch: str, base: str = "origin/dev") -> PortResult`, where `PortResult` is
    `(status: Literal["ported", "manual", "nothing"], reasons: list[str], port_branch: str | None, original_sha: str)`;
  - `main(argv) -> int`, which returns 0 for ported or nothing, and 3 for manual.

**What `port` does.** It works in a temporary `git worktree` under `$TMPDIR` and never moves `branch`.

1. Read `orig` (the branch head) and `mb = merge-base(branch, base)`.
   - If `git log --no-merges mb..branch -- .github/workflows/ci.yml` is empty, the result is
     "nothing". A net-zero diff isn't enough, because the commits still touch `ci.yml`.
   - If any non-merge commit in `mb..branch` touches another file under `.github/workflows/`, it's
     manual.
   - If `ci.yml` at `mb` has no full-suite `paths`, it's manual: "branch was cut after the cutover".
2. Compute `path_deltas(ci@mb, ci@branch)` from per-job, per-row de-duplicated tokens. These cases
   go to `manual`:
   - the two docs differ with every full-suite row's `paths` removed;
   - a row was added, removed or renamed;
   - an argument was added to or removed from only some of the jobs that run the row;
   - a delta's shard is absent from the data file at `base`.
3. Replay. Run `git worktree add --detach <tmp> <base>`. For each commit in
   `rev-list --reverse --no-merges mb..branch`, take
   `git diff --binary --full-index --no-color --no-ext-diff c^ c -- . ':!.github/workflows/ci.yml'`
   and run `git apply --3way --index`. Without `--binary --full-index`, binary files fail on git 2.39. Skip it if the diff is empty; abort as manual ("conflict in
   <files>") if the apply fails. Otherwise `git commit -C <c>`.
4. Check against `git merge-tree --write-tree base branch`. If it reports conflicts in any file other
   than `ci.yml`, the result is manual. Otherwise
   `git diff --quiet <mt-tree> HEAD -- . ':!.github/workflows/ci.yml' ':!tldw_Server_API/tests/full_suite_shards.yml'`
   must pass; if it doesn't, the result is manual ("replay differs from merge").
5. Apply `edit_data_text` and commit with the message "Move shard selections to full_suite_shards.yml".
6. Run the guard in the worktree; on failure, the result is manual.
7. Before calling it ported, assert that `git log --no-merges <base>..HEAD -- .github/workflows` is
   empty; otherwise it's manual. On success, run `git branch -f port/<branch> HEAD`, print
   `git push --force-with-lease=refs/heads/<branch>:<orig> origin port/<branch>:refs/heads/<branch>`,
   and return ported. Remove the worktree on every path.

**What `edit_data_text` does.** It splits with `keepends=True`. To add, it finds the `  <shard>:`
line, then its `    paths:` line, and inserts `      - <arg>` after the last item using the line
ending of the line before it. To remove, it deletes that item line. An add that's already present,
or a remove that's already absent, is skipped, because dev already has that change. A missing shard
block raises `ShardsError`. A delta on a shard that has `paths_by_job` is manual (`path_deltas`
reports it), because putting it into `paths` alone would silently miss the overridden job.

- [ ] **Step 1: Write the failing tests.**
  - Fixture repos are built in `tmp_path` with `git -c user.name=t -c user.email=t@t`:
    - commit A has the Task 3 fixture `ci.yml` and test files;
    - `dev` has commit B, which runs `migrate_text` on A;
    - each feature branch starts from A.
  - Assert every outcome from `PortResult`, and that `rev-parse branch == orig` afterwards.

  ```python
  # Every "ported" test asserts: the port tree equals `git merge-tree --write-tree base branch` outside
  # ci.yml and the data file, and `git log base..port -- .github/workflows` is empty.
  def test_port_moves_an_added_path_into_the_data_file():  # adds a test file, a binary fixture (NUL bytes) and the arg in every job of s1 -> "ported"; data file lists it under s1.paths; the test file and fixture are on the port tip
  def test_port_drops_a_commit_that_only_touched_ci_yml():  # branch: commit 1 test file, commit 2 ci.yml only -> port has exactly 2 commits over base (commit 1 + data commit)
  def test_port_with_a_clean_dev_merge_is_ported():
  def test_port_with_a_hand_resolved_merge_is_manual():  # reasons contain "conflict in"
  def test_port_with_an_evil_merge_is_manual():  # merge commit carries an extra change of its own -> reasons contain "replay differs from merge"
  def test_net_zero_ci_edit_is_still_ported():  # add then remove an arg -> not "nothing"; no workflow commits remain
  def test_other_workflow_file_edit_is_manual():
  def test_delta_already_on_dev_is_skipped():
  def test_delta_on_a_paths_by_job_shard_is_manual():
  def test_partial_job_add_is_manual():  # arg added only to the linux job of a shared row
  def test_non_path_ci_change_is_manual():  # branch also edits a step name
  def test_untouched_ci_yml_is_nothing():
  def test_original_branch_and_worktrees_untouched():  # after a manual outcome: same sha, `git worktree list` has one entry
  def test_edit_data_text_keeps_comments_and_crlf():  # CRLF data text with comments -> added line ends "\r\n"; every other line byte-identical
  ```

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement `port_shard_edits.py`** as described above.

- [ ] **Step 4: Run the tests again.** Task 5 and all of `test_full_suite_shards.py` pass.

- [ ] **Step 5: Commit** "Add a port script for branches that edit shard paths in ci.yml".

### Task 6: The cutover commit (generated) and docs

**Files:**
- Generated: `.github/workflows/ci.yml` and `tldw_Server_API/tests/full_suite_shards.yml`
- Modify:
  - `Helper_Scripts/ci/check_shard_coverage.py` (the uncovered-file message, and the `--write-baseline`
    header template around lines 178–183, now naming the data file);
  - `Helper_Scripts/ci/shard_coverage_baseline.txt` (header);
  - `Helper_Scripts/ci/shard_coverage_ignore.txt` (line 1);
  - `tldw_Server_API/tests/CI/test_license_first_workflow_contracts.py` (the existing `fetch-depth`
    pin around line 1412 becomes the new expression; nothing else);
  - `Docs/Development/CI-Speedups.md` (point to the data file and the port script). If
    `Docs/Published` mirrors it, run `Helper_Scripts/refresh_docs_published.sh` and include the
    mirror diff.
- Test: `tldw_Server_API/tests/CI/test_full_suite_shards.py`

- [ ] **Step 1: Write the failing tests** against the real repo:
  - `test_repo_data_file_validates`: `validate(yaml.safe_load(ci.yml), load(data)) == []`;
  - `test_repo_run_steps_resolve_before_pytest`: every step whose script contains `$TEST_PATHS` holds
    the resolver line before any `set +e` and before the `$TEST_PATHS` line.

- [ ] **Step 2: Run them and see them fail**, because the data file doesn't exist yet.

- [ ] **Step 3: Rebase onto the latest dev and generate.** First `git fetch origin dev` and rebase the
  branch onto `origin/dev`; it isn't pushed yet. Then run
  `python Helper_Scripts/ci/full_suite_shards.py migrate`, save its stdout as
  `$TMPDIR/migrate-notes.txt`, then make the hand edits listed under Files.

- [ ] **Step 4: Verify.** Run under the guard:
  - `tldw_Server_API/tests/CI`;
  - `tldw_Server_API/tests/Notes_Graph/integration/test_semantic_vectors_pg.py::test_notes_graph_ci_shard_requires_pgvector_service_and_failure_flag`,
    with `TLDW_TEST_NO_DOCKER=1` so that it can't start a Postgres container;
  - `python Helper_Scripts/ci/check_shard_coverage.py`, which must exit 0 with the same
    `new_uncovered=0` and baseline count as before;
  - `python Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev`, which must pass;
  - `python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"`.

  Compare the test failures with an `origin/dev` run of the same targets. Any failure the branch
  adds is a blocker.

- [ ] **Step 5: Commit** "Read full-suite shard selections from full_suite_shards.yml". Record the
  generating command in the commit body.

### Task 7: Review, PR, landing

- [ ] **Step 1: Review.** A clean-subagent review of `origin/dev..HEAD`
  (superpowers:requesting-code-review, opus) against the spec and this plan. Fix every finding, then
  re-run Task 6 Step 4.
- [ ] **Step 2: Ask the owner for the ADR-004 Change summary, or a waiver.** This PR isn't covered
  by any waiver.
- [ ] **Step 3: Open the PR to `dev`.** The body includes:
  - what changed and why;
  - that dev-PR CI gains nothing and test PRs stop triggering the contract lane;
  - the equivalence notes;
  - the local evidence (dev-PR CI is sanity-only);
  - "ADR required: no" with the spec's reason;
  - that `linux-313`, macOS and Windows are first exercised live at the next release run;
  - the owner's Change summary.

  Arm it with `gh pr merge <n> --auto --merge` right after opening, while its required checks are
  still pending. If `mergeStateStatus` is already `CLEAN`, `--auto` would merge at once
  (`Docs/Development/CI_REQUIRED_GATES.md` around lines 351–353), so wait for a new check run before
  arming.
- [ ] **Step 4: Refresh only when no PR ahead touches workflows.** Any PR that lands ahead of the
  cutover after a refresh and edits `ci.yml` paths makes it DIRTY. Any other workflow change ahead
  makes the queue's rebase fail with a workflow refusal. Either way it's evicted at the front.
  - Watch the line: every armed PR whose arm time is earlier than this PR's.
  - Refresh once none of the PRs still ahead touches `.github/workflows/`, checked with read-only,
    paginated file lists (17 PRs show 100+ files). Most such PRs are evicted on the way and go to
    the back.
  - To refresh, merge dev in (`git merge origin/dev`). Always take dev's `ci.yml`
    (`git checkout origin/dev -- .github/workflows/ci.yml`), re-run `migrate` (which regenerates the
    data file too), re-apply the Task 6 hand edits, and re-run Task 6 Step 4. Then push without
    force (owner rule, 2026-12-21).
  - After each landing ahead, re-check, and refresh again if a workflow change landed.
- [ ] **Step 5: After it merges.**
  - For each of my own open PRs that still edits `ci.yml` paths, run `port_shard_edits.py`, then run
    the local gate and push with lease. That's only if the owner allows it for armed PRs; otherwise
    leave them to their conflict eviction.
  - Watch the next nightly's `linux-312` shards and the shard-coverage guard.
  - Don't push to other sessions' branches.
