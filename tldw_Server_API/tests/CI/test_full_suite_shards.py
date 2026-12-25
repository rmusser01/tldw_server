"""Full-suite shard selections live in tldw_Server_API/tests/full_suite_shards.yml (spec 2026-12-21).

These tests run in the full suite's tests/CI shard only; nothing here is part of dev-PR CI.
"""

from __future__ import annotations

import copy
import io
import re
import sys
from pathlib import Path

import pytest
import yaml
from Helper_Scripts.ci.check_shard_coverage import main as coverage_main
from Helper_Scripts.ci.full_suite_shards import (
    DEFAULT_CI_FILE,
    DEFAULT_SHARDS_FILE,
    ShardsError,
    equivalence,
    full_suite_jobs,
    load,
    load_text,
    main,
    merged_workflow,
    migrate_text,
    shard_paths,
    validate,
)

DATA = """\
version: 1
jobs:
  - job-a
  - job-b
shards:
  s1:
    paths:
      - x
      - y
  acp:
    paths:
      - f1
      - f2
    paths_by_job:
      job-a:
        - dir
"""

FULL_HISTORY = "${{ matrix.shard.full_history == true && '0' || '1' }}"


def _ci() -> dict:
    """Two full-suite jobs sharing one row list, as a YAML anchor would make them."""
    rows = [{"name": "s1"}, {"name": "acp"}]
    return {
        "jobs": {
            "lint": {"steps": []},
            "job-a": {
                "env": {"SHARD_JOB": "job-a"},
                "strategy": {"matrix": {"shard": rows}},
                "steps": [{"uses": "actions/checkout@v4", "with": {"fetch-depth": FULL_HISTORY}}],
            },
            "job-b": {
                "env": {"SHARD_JOB": "${{ matrix.os == 'x' && 'job-b' || 'job-c' }}"},
                "strategy": {"matrix": {"os": ["x"], "shard": rows}},
                "steps": [{"uses": "actions/checkout@v4"}],
            },
        }
    }


# Task 1: loader and resolver


def test_paths_by_job_replaces_paths() -> None:
    data = load_text(DATA)
    assert shard_paths(data, "job-a", "acp") == ["dir"]
    assert shard_paths(data, "job-b", "acp") == ["f1", "f2"]


@pytest.mark.parametrize(("job", "shard"), [("", "s1"), ("job-z", "s1"), ("job-a", "nope")])
def test_lookup_failures_name_job_and_shard(job: str, shard: str) -> None:
    with pytest.raises(ShardsError, match=re.escape(f"{job}/{shard}")):
        shard_paths(load_text(DATA), job, shard)


def test_empty_selection_fails() -> None:
    data = load_text(DATA.replace("      - x\n      - y\n", "").replace("    paths:\n  acp", "    paths: []\n  acp"))
    with pytest.raises(ShardsError, match="job-a/s1: selects no arguments"):
        shard_paths(data, "job-a", "s1")


def test_load_rejects_repeated_shard_key() -> None:
    with pytest.raises(ShardsError, match="'s1' appears twice"):
        load_text(DATA + "  s1:\n    paths:\n      - z\n")


def test_load_rejects_boolean_key() -> None:
    with pytest.raises(ShardsError, match="not a string"):
        load_text(DATA + "  on:\n    paths:\n      - z\n")


def test_scalar_paths_are_refused_not_split_into_characters() -> None:
    data = load_text(DATA.replace("    paths:\n      - x\n      - y\n", "    paths: xy\n"))
    with pytest.raises(ShardsError, match="job-a/s1: paths must be a list"):
        shard_paths(data, "job-a", "s1")


def test_load_rejects_unknown_version() -> None:
    with pytest.raises(ShardsError, match="version: 1"):
        load_text(DATA.replace("version: 1", "version: 2"))


def test_cli_writes_lf_only_bytes_even_on_crlf_stdout(tmp_path, monkeypatch) -> None:
    (tmp_path / "s.yml").write_text(DATA, encoding="utf-8")
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, newline="\r\n"))
    assert main(["paths", "--job", "job-b", "--shard", "s1", "--shards-file", str(tmp_path / "s.yml")]) == 0
    sys.stdout.flush()
    assert raw.getvalue() == b"x y\n"


def test_cli_failure_exits_2_with_nothing_on_stdout(tmp_path, capsys) -> None:
    (tmp_path / "s.yml").write_text(DATA, encoding="utf-8")
    assert main(["paths", "--job", "job-b", "--shard", "nope", "--shards-file", str(tmp_path / "s.yml")]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "job-b/nope" in err


# Task 2: merged workflow and validation


def test_full_suite_jobs_are_the_matrix_shard_jobs() -> None:
    assert full_suite_jobs(_ci()) == ["job-a", "job-b"]


def test_validate_accepts_clean_fixture() -> None:
    assert validate(_ci(), load_text(DATA)) == []


def _with(mutate):
    ci, data = _ci(), load_text(DATA)
    mutate(ci, data)
    return validate(ci, data)


def _row0(ci: dict) -> dict:
    return ci["jobs"]["job-a"]["strategy"]["matrix"]["shard"][0]


def _add_docs(ci: dict, data: dict, full_history: object = None) -> None:
    data["shards"]["s1"]["paths"].append("tldw_Server_API/tests/Docs")
    if full_history is not None:
        _row0(ci)["full_history"] = full_history


def _dead_override(ci: dict, data: dict) -> None:
    ci["jobs"]["job-b"]["strategy"]["matrix"]["shard"] = [{"name": "s1"}]
    data["shards"]["acp"]["paths_by_job"]["job-b"] = ["q"]


VALIDATE_CASES = [
    ("row without selection", lambda c, d: c["jobs"]["job-a"]["strategy"]["matrix"]["shard"].append({"name": "ghost"}),
     "ghost: no selection"),
    ("unused shard", lambda c, d: d["shards"].update(unused={"paths": ["z"]}), "unused: not run by any job"),
    ("unknown override job", lambda c, d: d["shards"]["acp"]["paths_by_job"].update({"job-z": ["q"]}),
     "job-z: not a full-suite job"),
    ("jobs list", lambda c, d: d["jobs"].remove("job-b"), "jobs list"),
    ("non-string item", lambda c, d: d["shards"]["s1"]["paths"].append(123), "not a string"),
    ("whitespace item", lambda c, d: d["shards"]["s1"]["paths"].append("a b"), "whitespace"),
    ("repeated item", lambda c, d: d["shards"]["s1"]["paths"].append("x"), "repeated"),
    ("unknown shard key", lambda c, d: d["shards"]["s1"].update(pahts=["x"]), "unknown key"),
    ("unknown top-level key", lambda c, d: d.update(extra=1), "unknown key"),
    ("string full_history", lambda c, d: _row0(c).update(full_history="true"), "must be true or false"),
    ("Docs without full_history", lambda c, d: _add_docs(c, d), "needs full_history"),
    ("Docs in a job whose checkout ignores it", lambda c, d: _add_docs(c, d, True), "checkout"),
    ("row keeps paths", lambda c, d: _row0(c).update(paths="x y"), "still has paths"),
    ("SHARD_JOB missing", lambda c, d: c["jobs"]["job-b"].pop("env"), "job-b: SHARD_JOB"),
    ("SHARD_JOB picks another job", lambda c, d: c["jobs"]["job-b"]["env"].update(
        SHARD_JOB="${{ matrix.os == 'x' && 'job-c' || 'job-b' }}"), "job-b: SHARD_JOB resolves to 'job-c'"),
    ("override for a job that skips the shard", _dead_override, "paths_by_job key job-b: that job does not run"),
    ("repeated row name", lambda c, d: c["jobs"]["job-a"]["strategy"]["matrix"]["shard"].append({"name": "s1"}),
     "job-a/s1: row name repeated"),
    ("step uses TEST_PATHS unresolved", lambda c, d: c["jobs"]["job-a"]["steps"].append(
        {"name": "Run", "run": "pytest $TEST_PATHS\n"}), "job-a/Run: must resolve TEST_PATHS"),
    ("row keeps paths names the port script", lambda c, d: _row0(c).update(paths="x"), "port_shard_edits.py"),
]


@pytest.mark.parametrize(("mutate", "expected"), [case[1:] for case in VALIDATE_CASES],
                         ids=[case[0] for case in VALIDATE_CASES])
def test_validate_reports(mutate, expected: str) -> None:
    problems = _with(mutate)
    assert any(expected in problem for problem in problems), problems


def test_merged_workflow_fills_each_job_independently() -> None:
    ci = _ci()
    before = copy.deepcopy(ci)
    merged = merged_workflow(ci, load_text(DATA))
    rows = {job: {r["name"]: r["paths"] for r in merged["jobs"][job]["strategy"]["matrix"]["shard"]}
            for job in ("job-a", "job-b")}
    assert rows == {"job-a": {"s1": "x y", "acp": "dir"}, "job-b": {"s1": "x y", "acp": "f1 f2"}}
    assert ci == before


def test_merged_workflow_leaves_rows_that_have_paths() -> None:
    ci = _ci()
    ci["jobs"]["job-a"]["strategy"]["matrix"]["shard"] = [{"name": "s1", "paths": "p"}]
    merged = merged_workflow(ci, load_text(DATA))
    assert merged["jobs"]["job-a"]["strategy"]["matrix"]["shard"] == [{"name": "s1", "paths": "p"}]


# Task 3: the one-time migration and its equivalence check

FIXTURE = (Path(__file__).parent / "fixtures" / "full_suite_shards_ci.yml").read_text(encoding="utf-8")


def _migrated() -> tuple[str, dict, dict]:
    new_ci, data_text = migrate_text(FIXTURE)
    return new_ci, yaml.safe_load(new_ci), load_text(data_text)


def test_migrate_round_trip_is_equivalent() -> None:
    new_ci, new_doc, data = _migrated()
    problems, notes = equivalence(yaml.safe_load(FIXTURE), new_doc, data)
    assert problems == []
    assert notes == ["job-b/order-shard: order differs, using job-a's"]
    assert validate(new_doc, data) == []
    assert "matrix.shard.paths" not in new_ci


def test_majority_list_becomes_paths() -> None:
    data = _migrated()[2]
    acp = data["shards"]["acp-like"]
    assert acp["paths"] == [f"tldw_Server_API/tests/Acp/test_{n}.py" for n in ("one", "two", "three")]
    assert acp["paths_by_job"] == {"job-a": ["tldw_Server_API/tests/Acp"]}
    assert data["shards"]["repeat-shard"] == {"paths": ["tldw_Server_API/tests/Repeat"]}


def test_docs_rows_get_full_history_and_row_comments_are_copied() -> None:
    new_ci, data_text = migrate_text(FIXTURE)
    new_doc = yaml.safe_load(new_ci)
    for job in ("job-a", "job-b"):
        rows = {row["name"]: row for row in new_doc["jobs"][job]["strategy"]["matrix"]["shard"]}
        assert rows["docs-two"]["full_history"] is True
        assert "full_history" not in rows["common"]
    assert "  # common comment: the shared rows start here.\n  common:\n" in data_text
    assert "# common comment: the shared rows start here." in new_ci


def test_run_steps_resolve_before_set_e() -> None:
    new_ci, new_doc, _ = _migrated()
    assert new_ci.count("full_suite_shards.py paths --job") == 5
    steps = [
        step["run"]
        for job in full_suite_jobs(new_doc)
        for step in new_doc["jobs"][job]["steps"]
        if "$TEST_PATHS" in step.get("run", "")
    ]
    assert len(steps) == 6
    for script in steps:
        lines = script.split("\n")
        resolver = next(i for i, line in enumerate(lines) if "full_suite_shards.py paths" in line)
        set_e = next((i for i, line in enumerate(lines) if line.strip() == "set +e"), len(lines))
        # The resolver's own empty check also names $TEST_PATHS; the first other line is pytest's.
        first_use = next(i for i, line in enumerate(lines) if "$TEST_PATHS" in line and "[ -n" not in line)
        assert resolver < set_e and resolver < first_use
    legacy = new_doc["jobs"]["job-c"]["steps"][2]["run"]
    assert "full_suite_shards.py" not in legacy


def test_shard_job_env_names_each_job() -> None:
    _, new_doc, _ = _migrated()
    values = {job: new_doc["jobs"][job]["env"]["SHARD_JOB"] for job in full_suite_jobs(new_doc)}
    release = "${{ matrix.os == 'windows-latest' && 'job-f' || 'job-e' }}"
    assert values == {"job-a": "job-a", "job-b": "job-b", "job-c": "job-c", "job-d": "job-d",
                      "job-e": release, "job-f": release}
    assert all("TEST_PATHS" not in new_doc["jobs"][job]["env"] for job in values)


def test_migrate_refuses_unexpected_counts() -> None:
    line = "          fetch-depth: ${{ contains(matrix.shard.paths, 'tldw_Server_API/tests/Docs') && '0' || '1' }}\n"
    assert FIXTURE.count(line) == 2
    with pytest.raises(ShardsError, match="fetch-depth: expected 2, found 1"):
        migrate_text(FIXTURE.replace(line, "", 1))


def test_migrate_refuses_already_migrated_input() -> None:
    with pytest.raises(ShardsError, match="already migrated"):
        migrate_text(_migrated()[0])


def test_equivalence_reports_a_changed_selection() -> None:
    _, new_doc, data = _migrated()
    data["shards"]["common"]["paths"].append("tldw_Server_API/tests/Extra")
    problems, _ = equivalence(yaml.safe_load(FIXTURE), new_doc, data)
    assert any(problem.startswith("job-a/common: selects") for problem in problems), problems


def test_equivalence_reports_an_edit_outside_the_shards() -> None:
    _, new_doc, data = _migrated()
    new_doc["jobs"]["lint"]["runs-on"] = "macos-latest"
    problems, _ = equivalence(yaml.safe_load(FIXTURE), new_doc, data)
    assert problems == ["workflow differs outside the shard selections: ['jobs']"]


# Task 4: the coverage guard reads the data file when it exists


def _guard_repo(tmp_path: Path, data: str | None, rows: str) -> Path:
    (tmp_path / ".github/workflows").mkdir(parents=True)
    (tmp_path / ".github/workflows/ci.yml").write_text(
        "jobs:\n  full:\n    env:\n      SHARD_JOB: full\n    strategy:\n      matrix:\n        shard:\n"
        + rows
        + "    steps:\n      - uses: actions/checkout@v4\n",
        encoding="utf-8",
    )
    for name in ("A/test_a.py", "B/test_b.py"):
        (tmp_path / "tldw_Server_API/tests" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "tldw_Server_API/tests" / name).write_text("", encoding="utf-8")
    if data is not None:
        (tmp_path / "tldw_Server_API/tests/full_suite_shards.yml").write_text(data, encoding="utf-8")
    return tmp_path


GUARD_DATA = "version: 1\njobs:\n  - full\nshards:\n  s1:\n    paths:\n      - tldw_Server_API/tests/A\n"


def test_guard_uses_data_file_when_present(tmp_path, capsys) -> None:
    repo = _guard_repo(tmp_path, GUARD_DATA, "          - name: s1\n")
    assert coverage_main(["--repo-root", str(repo)]) == 1
    assert "tldw_Server_API/tests/B/test_b.py" in capsys.readouterr().err
    data = repo / "tldw_Server_API/tests/full_suite_shards.yml"
    data.write_text(GUARD_DATA + "      - tldw_Server_API/tests/B\n", encoding="utf-8")
    assert coverage_main(["--repo-root", str(repo)]) == 0


def test_guard_reports_validation_problems(tmp_path, capsys) -> None:
    repo = _guard_repo(tmp_path, GUARD_DATA + "  unused:\n    paths:\n      - z\n", "          - name: s1\n")
    assert coverage_main(["--repo-root", str(repo)]) == 1
    assert "unused: not run by any job" in capsys.readouterr().err


def test_guard_without_data_file_is_unchanged(tmp_path, capsys) -> None:
    rows = "          - name: s1\n            paths: tldw_Server_API/tests/A\n"
    repo = _guard_repo(tmp_path, None, rows)
    assert coverage_main(["--repo-root", str(repo)]) == 1
    assert "tldw_Server_API/tests/B/test_b.py" in capsys.readouterr().err
    ci = repo / ".github/workflows/ci.yml"
    ci.write_text(ci.read_text(encoding="utf-8").replace("tests/A\n", "tests/A tldw_Server_API/tests/B\n"),
                  encoding="utf-8")
    assert coverage_main(["--repo-root", str(repo)]) == 0


# Task 6: the real ci.yml and data file after the cutover

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_repo_data_file_validates() -> None:
    ci_doc = yaml.safe_load((REPO_ROOT / DEFAULT_CI_FILE).read_text(encoding="utf-8"))
    assert validate(ci_doc, load(REPO_ROOT / DEFAULT_SHARDS_FILE)) == []


def test_repo_run_steps_resolve_before_pytest() -> None:
    ci_doc = yaml.safe_load((REPO_ROOT / DEFAULT_CI_FILE).read_text(encoding="utf-8"))
    scripts = [
        (job, step["run"])
        for job in full_suite_jobs(ci_doc)
        for step in ci_doc["jobs"][job]["steps"]
        if "$TEST_PATHS" in step.get("run", "")
    ]
    assert len(scripts) == 6
    for job, script in scripts:
        lines = script.split("\n")
        resolver = next(i for i, line in enumerate(lines) if "full_suite_shards.py paths --job" in line)
        set_e = next((i for i, line in enumerate(lines) if line.strip() == "set +e"), len(lines))
        first_use = next(i for i, line in enumerate(lines) if "$TEST_PATHS" in line and "[ -n" not in line)
        assert resolver < set_e and resolver < first_use, job
