#!/usr/bin/env python3
"""Full-suite shard selections: load, resolve and validate them.

``.github/workflows/ci.yml`` lists which shards each full-suite job runs and how they run.
``tldw_Server_API/tests/full_suite_shards.yml`` says which pytest arguments each shard selects.
The run steps call ``paths``. The coverage guard and the CI contract tests read rows through
``merged_workflow``.

This module imports only the standard library and PyYAML, because ci.yml runs it by path.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

DEFAULT_SHARDS_FILE = "tldw_Server_API/tests/full_suite_shards.yml"
DEFAULT_CI_FILE = ".github/workflows/ci.yml"
DOCS_PREFIX = "tldw_Server_API/tests/Docs"
_TOP_KEYS = {"version", "jobs", "shards"}
_SHARD_KEYS = {"paths", "paths_by_job"}

# Text the one-time ``migrate`` rewrites in ci.yml, with how often each appears today.
OLD_FETCH_DEPTH = "${{ contains(matrix.shard.paths, 'tldw_Server_API/tests/Docs') && '0' || '1' }}"
NEW_FETCH_DEPTH = "${{ matrix.shard.full_history == true && '0' || '1' }}"
TEST_PATHS_ENV = "TEST_PATHS: ${{ matrix.shard.paths }}"
OLD_MARKER = "# TEST_PATHS is a matrix-provided list of pytest path arguments."
NEW_MARKER = "# TEST_PATHS comes from tldw_Server_API/tests/full_suite_shards.yml, resolved above."
MKDIR_LINE = 'mkdir -p "$RESULTS_DIR"'
COVERAGE_COMMENT = "# Helper_Scripts/ci/shard_coverage_baseline.txt; shrink it over time."
COVERAGE_NOTE = "# Shard selections live in tldw_Server_API/tests/full_suite_shards.yml."
RESOLVER_LINES = (
    'TEST_PATHS="$(python Helper_Scripts/ci/full_suite_shards.py paths --job "$SHARD_JOB" --shard "$SHARD_NAME")"',
    "TEST_PATHS=\"${TEST_PATHS%$'\\r'}\"",
    '[ -n "$TEST_PATHS" ] || { echo "::error::no test paths for $SHARD_JOB/$SHARD_NAME"; exit 1; }',
)
REAL_COUNTS = {"fetch-depth": 2, "env": 5, "marker": 5, "coverage-comment": 1}
DATA_HEADER = """\
# Which tests each full-suite shard runs. ci.yml lists the shards each job runs and how they run;
# this file says what each one selects. Adding or moving a test file edits only this file.
# One pytest argument per item, in the order pytest receives them. Shell globs are expanded by bash
# in the run step, as before. Check it with: python Helper_Scripts/ci/check_shard_coverage.py
version: 1
jobs:  # the full-suite job ids that read this file; the resolver rejects any other
"""


class ShardsError(ValueError):
    """The data file is malformed or a lookup failed."""


class _StrictLoader(yaml.SafeLoader):
    """A SafeLoader that rejects repeated and non-string mapping keys.

    PyYAML keeps the last of two repeated keys silently, which would drop a shard's tests, and
    YAML 1.1 reads keys such as ``on`` or ``no`` as booleans.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            line = key_node.start_mark.line + 1
            if not isinstance(key, str):
                raise ShardsError(f"line {line}: key {key!r} is not a string; quote it")
            if key in seen:
                raise ShardsError(f"line {line}: {key!r} appears twice")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_text(text: str) -> dict:
    """Parse the data file's text, rejecting repeated or non-string keys and unknown versions."""
    try:
        data = yaml.load(text, Loader=_StrictLoader)  # nosec B506 - _StrictLoader is a SafeLoader subclass.
    except yaml.YAMLError as exc:
        raise ShardsError(f"not valid YAML: {exc}") from None
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ShardsError("expected a mapping with version: 1")
    return data


def load(path: Path) -> dict:
    """Read and parse the data file at ``path``."""
    return load_text(Path(path).read_text(encoding="utf-8"))


def shard_paths(data: dict, job: str, shard: str) -> list[str]:
    """Return the pytest arguments ``shard`` selects in ``job``.

    Raises:
        ShardsError: The job is not listed under ``jobs``, the shard is unknown, or the selection
            is empty. An unknown job must fail: it would otherwise skip ``paths_by_job`` silently.
    """
    where = f"{job}/{shard}"
    if job not in (data.get("jobs") or []):
        raise ShardsError(f"{where}: job is not listed under jobs in {DEFAULT_SHARDS_FILE}")
    entry = (data.get("shards") or {}).get(shard)
    if not isinstance(entry, dict):
        raise ShardsError(f"{where}: no such shard in {DEFAULT_SHARDS_FILE}")
    args = (entry.get("paths_by_job") or {}).get(job, entry.get("paths"))
    if not args:
        raise ShardsError(f"{where}: selects no arguments")
    if not isinstance(args, list):
        raise ShardsError(f"{where}: paths must be a list, one pytest argument per item")
    return list(args)


def full_suite_jobs(ci_doc: dict) -> list[str]:
    """Return the ids of jobs whose ``strategy.matrix`` has a ``shard`` key, in file order."""
    return [
        name
        for name, job in (ci_doc.get("jobs") or {}).items()
        if isinstance(job, dict) and "shard" in ((job.get("strategy") or {}).get("matrix") or {})
    ]


def merged_workflow(ci_doc: dict, data: dict | None) -> dict:
    """Return a copy of ``ci_doc`` whose full-suite rows carry ``paths`` as space-joined strings.

    Rows that already have ``paths`` (the layout before the cutover) are left alone, and
    ``data=None`` returns the copy unchanged. Rows shared between jobs through a YAML anchor are
    copied per job, so a ``paths_by_job`` override reaches only its own job.
    """
    doc = copy.deepcopy(ci_doc)
    if data is None:
        return doc
    for job in full_suite_jobs(doc):
        job_doc = doc["jobs"][job]
        job_doc["strategy"] = strategy = dict(job_doc["strategy"])
        strategy["matrix"] = matrix = dict(strategy["matrix"])
        matrix["shard"] = [dict(row) for row in matrix["shard"]]
        for row in matrix["shard"]:
            if "paths" not in row:
                row["paths"] = " ".join(shard_paths(data, job, row["name"]))
    return doc


def load_ci_workflow(repo_root: Path) -> dict:
    """Parse ci.yml under ``repo_root``, with the data file's selections merged in if it exists."""
    doc = yaml.safe_load((repo_root / DEFAULT_CI_FILE).read_text(encoding="utf-8"))
    shards_file = repo_root / DEFAULT_SHARDS_FILE
    return merged_workflow(doc, load(shards_file) if shards_file.exists() else None)


def _checkout_reads_full_history(job_doc: dict) -> bool:
    return any(
        str(step.get("uses", "")).startswith("actions/checkout")
        and "matrix.shard.full_history" in str((step.get("with") or {}).get("fetch-depth", ""))
        for step in job_doc.get("steps") or []
        if isinstance(step, dict)
    )


def _list_problems(label: str, items: object) -> list[str]:
    if not isinstance(items, list):
        return [f"{label}: must be a list"]
    problems = []
    for item in items:
        if not isinstance(item, str):
            problems.append(f"{label}: {item!r} is not a string")
        elif not item or any(ch.isspace() for ch in item):
            problems.append(f"{label}: {item!r} contains whitespace or is empty")
    strings = [item for item in items if isinstance(item, str)]
    problems += [f"{label}: {item!r} is repeated" for item in sorted({i for i in strings if strings.count(i) > 1})]
    return problems


_OS_PICK = re.compile(r"^\$\{\{ matrix\.os == '([^']+)' && '([^']+)' \|\| '([^']+)' \}\}$")


def _resolved_shard_job(job_doc: dict) -> str:
    """Return what ``env.SHARD_JOB`` evaluates to in this job: a literal, or the ``matrix.os`` pick."""
    value = str((job_doc.get("env") or {}).get("SHARD_JOB", ""))
    pick = _OS_PICK.match(value)
    if not pick:
        return value
    oses = job_doc["strategy"]["matrix"].get("os") or []
    oses = oses if isinstance(oses, list) else [oses]
    if len(oses) != 1:
        return f"<one of {len(oses)} matrix.os values>"
    return pick.group(2) if oses[0] == pick.group(1) else pick.group(3)


def _run_step_problems(job: str, job_doc: dict) -> list[str]:
    """Every step that uses ``$TEST_PATHS`` resolves it first, before ``set +e`` and before any use."""
    problems = []
    for step in job_doc.get("steps") or []:
        script = step.get("run") if isinstance(step, dict) else None
        if not isinstance(script, str) or "$TEST_PATHS" not in script:
            continue
        lines = [line.strip() for line in script.split("\n")]
        start = next((i for i, line in enumerate(lines) if line == RESOLVER_LINES[0]), None)
        set_e = next((i for i, line in enumerate(lines) if line == "set +e"), len(lines))
        first_use = next((i for i, line in enumerate(lines) if "$TEST_PATHS" in line and line not in RESOLVER_LINES),
                         len(lines))
        if start is None or tuple(lines[start:start + 3]) != RESOLVER_LINES or start > min(set_e, first_use):
            problems.append(f"{job}/{step.get('name')}: must resolve TEST_PATHS with the three resolver lines "
                            "before set +e and before using it")
    return problems


def _row_problems(ci_doc: dict, data: dict, shards: dict) -> tuple[list[str], set[tuple[str, str]]]:
    problems: list[str] = []
    runs: set[tuple[str, str]] = set()
    for job in full_suite_jobs(ci_doc):
        job_doc = ci_doc["jobs"][job]
        resolved = _resolved_shard_job(job_doc)
        if resolved != job:
            problems.append(f"{job}: SHARD_JOB resolves to {resolved!r}, not this job's id")
        problems += _run_step_problems(job, job_doc)
        reads_history = _checkout_reads_full_history(job_doc)
        names: set[str] = set()
        for row in job_doc["strategy"]["matrix"]["shard"]:
            name = row.get("name")
            if name in names:
                problems.append(f"{job}/{name}: row name repeated in this job")
            names.add(name)
            if "paths" in row:
                problems.append(
                    f"{job}/{name}: still has paths in ci.yml; move them to {DEFAULT_SHARDS_FILE}. A branch cut "
                    "before the move can run python Helper_Scripts/ci/port_shard_edits.py <branch> from an "
                    "up-to-date dev checkout"
                )
                continue
            if name not in shards:
                problems.append(f"{name}: no selection in {DEFAULT_SHARDS_FILE} (run by {job})")
                continue
            runs.add((job, name))
            full_history = row.get("full_history", False)
            if not isinstance(full_history, bool):
                problems.append(f"{job}/{name}: full_history must be true or false, not {full_history!r}")
            try:
                args = shard_paths(data, job, name)
            except ShardsError as exc:
                problems.append(str(exc))
                continue
            if any(isinstance(arg, str) and arg.startswith(DOCS_PREFIX) for arg in args):
                if full_history is not True:
                    problems.append(f"{job}/{name}: selects {DOCS_PREFIX}, so it needs full_history: true")
                elif not reads_history:
                    problems.append(
                        f"{job}/{name}: needs full history, but the job's checkout ignores matrix.shard.full_history"
                    )
    return problems, runs


def validate(ci_doc: dict, data: dict) -> list[str]:
    """Return every problem between ci.yml and the data file; an empty list means they agree.

    Rules: (1) every full-suite row has a selection; (2) every data-file shard and
    ``paths_by_job`` job runs that shard, and ``jobs`` matches ci.yml's full-suite jobs; (3) no
    selection is empty; (4) list items are strings, without whitespace, not repeated; (5) no unknown
    keys, and no row name repeated within a job; (6) ``full_history`` is a boolean; (7) a shard
    selecting tests/Docs has ``full_history: true`` in a job whose checkout reads it; (8) no
    full-suite row keeps ``paths``; (9) each job's ``env.SHARD_JOB`` evaluates to its own id;
    (10) every run step using ``$TEST_PATHS`` resolves it first, before ``set +e``.
    """
    jobs = full_suite_jobs(ci_doc)
    shards = data.get("shards") if isinstance(data.get("shards"), dict) else {}
    problems = [f"{key}: unknown key at the top level" for key in data if key not in _TOP_KEYS]
    if set(data.get("jobs") or []) != set(jobs):
        problems.append(f"jobs list {data.get('jobs')} does not match ci.yml's full-suite jobs {jobs}")
    row_problems, runs = _row_problems(ci_doc, data, shards)
    problems += row_problems
    used = {name for _, name in runs}
    for name, entry in shards.items():
        if name not in used:
            problems.append(f"{name}: not run by any job")
        if not isinstance(entry, dict):
            problems.append(f"{name}: must be a mapping")
            continue
        problems += [f"{name}: unknown key {key!r}" for key in entry if key not in _SHARD_KEYS]
        by_job = entry.get("paths_by_job") or {}
        problems += [f"{name}: paths_by_job key {job}: not a full-suite job" for job in by_job if job not in jobs]
        problems += [
            f"{name}: paths_by_job key {job}: that job does not run this shard"
            for job in by_job
            if job in jobs and (job, name) not in runs
        ]
        if "paths" in entry:
            problems += _list_problems(f"{name}.paths", entry["paths"])
        for job, items in by_job.items():
            problems += _list_problems(f"{name}.paths_by_job.{job}", items)
    return problems


def yaml_scalar(text: str) -> str:
    """Return ``text`` as a YAML scalar: plain when it reads back unchanged, else double-quoted."""
    try:
        if yaml.safe_load(text) == text and not text.startswith(("*", "&", "!", "#", "%", "@", "`")):
            return text
    except yaml.YAMLError:
        pass
    return json.dumps(text)


def _dedup(tokens: list[str]) -> list[str]:
    return list(dict.fromkeys(tokens))


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _ends_block(line: str, floor: int) -> bool:
    """True for a non-blank, non-comment line at or left of ``floor``: the end of a nested block."""
    return bool(line.strip()) and _indent(line) <= floor and not line.lstrip().startswith("#")


def _job_spans(lines: list[str]) -> dict[str, tuple[int, int]]:
    """Map each job id under ``jobs:`` to its [start, end) line range."""
    start = next(i for i, line in enumerate(lines) if line.rstrip() == "jobs:")
    job_head = re.compile(r"^  ([A-Za-z0-9_-]+):\s*$")
    heads = [(i, m.group(1)) for i in range(start + 1, len(lines)) if (m := job_head.match(lines[i]))]
    return {name: (i, heads[n + 1][0] if n + 1 < len(heads) else len(lines)) for n, (i, name) in enumerate(heads)}


def _strip_rows(
    lines: list[str], spans: dict, jobs: list[str]
) -> tuple[set[int], dict[int, str], dict[str, list[str]]]:
    """Find the ``paths`` lines to drop, ``full_history`` lines to add, and comments above each row."""
    drop: set[int] = set()
    add_after: dict[int, str] = {}
    comments: dict[str, list[str]] = {}
    for job in jobs:
        start, end = spans[job]
        shard_line = next(i for i in range(start, end) if re.match(r"^\s+shard:", lines[i]))
        if lines[shard_line].split("shard:", 1)[1].strip().startswith("*"):
            continue  # rows come from another job's anchor
        floor, i, row = _indent(lines[shard_line]), shard_line + 1, None
        while i < end and not _ends_block(lines[i], floor):
            line = lines[i]
            if line.lstrip().startswith("- name:"):
                row = i
                name = line.split("- name:", 1)[1].strip()
                above = []
                while lines[row - 1 - len(above)].lstrip().startswith("#"):
                    above.insert(0, lines[row - 1 - len(above)].strip())
                comments.setdefault(name, above)
            match = re.match(r"^(\s+)paths:\s*(.*)$", line)
            if match:
                drop.add(i)
                block = []
                i += 1
                while not match.group(2).strip().startswith("*") and i < end and (
                    not lines[i].strip() or _indent(lines[i]) > len(match.group(1))
                ):
                    drop.add(i)
                    block.append(lines[i])
                    i += 1
                if row is not None and DOCS_PREFIX in " ".join(block).split():
                    add_after[row] = " " * (_indent(lines[row]) + 2) + "full_history: true\n"
                continue
            i += 1
    return drop, add_after, comments


def _env_head(lines: list[str], span: tuple[int, int]) -> tuple[int | None, str]:
    """Return a job's ``env:`` line index and what follows ``env:`` on it (an anchor, an alias, or "")."""
    line = next((i for i in range(*span) if lines[i].startswith("    env:")), None)
    return line, ("" if line is None else lines[line].split("env:", 1)[1].strip())


def _shard_job_values(doc: dict, lines: list[str], spans: dict, jobs: list[str]) -> dict[int, str]:
    """Map each ``TEST_PATHS`` env line to the ``SHARD_JOB`` value that replaces it.

    A job's own env gets its id. An anchored env shared by two jobs (the 3.13 release jobs) gets an
    expression that picks the id from ``matrix.os``.
    """
    heads = {job: _env_head(lines, spans[job]) for job in jobs}
    values = {}
    for job in jobs:
        env_line, head = heads[job]
        if env_line is None or head.startswith("*"):
            continue
        target = next((i for i in range(env_line + 1, spans[job][1]) if lines[i].strip() == TEST_PATHS_ENV), None)
        if target is None:
            continue
        sharing = [job]
        if head.startswith("&"):
            alias = "*" + head[1:].split()[0]
            sharing += [other for other in jobs if heads[other][1] == alias]
        if len(sharing) == 1:
            values[target] = job
            continue
        oses = {name: doc["jobs"][name]["strategy"]["matrix"].get("os") or [] for name in sharing}
        if len(sharing) != 2 or any(len(value) != 1 for value in oses.values()):
            raise ShardsError(f"env shared by {sharing}: expected two jobs with one matrix.os value each")
        first, second = sharing
        values[target] = f"${{{{ matrix.os == '{oses[second][0]}' && '{second}' || '{first}' }}}}"
    return values


def _data_text(doc: dict, jobs: list[str], comments: dict[str, list[str]]) -> tuple[str, list[str]]:
    lists: dict[str, dict[str, list[str]]] = {}
    for job in jobs:
        for row in doc["jobs"][job]["strategy"]["matrix"]["shard"]:
            lists.setdefault(row["name"], {})[job] = _dedup(str(row["paths"]).split())
    out = [DATA_HEADER] + [f"  - {job}\n" for job in jobs] + ["shards:\n"]
    notes = []
    for name, by_job in lists.items():
        votes = Counter(frozenset(v) for v in by_job.values())
        best = max(votes.values())
        winner = next(frozenset(v) for v in by_job.values() if votes[frozenset(v)] == best)
        first_job = next(job for job, v in by_job.items() if frozenset(v) == winner)
        paths = by_job[first_job]
        out += [f"  {line}\n" for line in comments.get(name, [])]
        out += [f"  {yaml_scalar(name)}:\n", "    paths:\n"] + [f"      - {yaml_scalar(a)}\n" for a in paths]
        overrides = {job: v for job, v in by_job.items() if frozenset(v) != winner}
        if overrides:
            out.append("    paths_by_job:\n")
            for job, v in overrides.items():
                out += [f"      {job}:\n"] + [f"        - {yaml_scalar(a)}\n" for a in v]
        notes += [f"{job}/{name}: order differs, using {first_job}'s"
                  for job, v in by_job.items() if frozenset(v) == winner and v != paths]
    return "".join(out), notes


def _check_count(found: int, expected: int, what: str) -> None:
    if found != expected:
        raise ShardsError(f"{what}: expected {expected}, found {found}")


def migrate_text(ci_text: str, expect: dict[str, int] | None = None) -> tuple[str, str]:
    """Return ``(new_ci_text, data_text)``: ci.yml without shard paths, and the data file.

    Line-based, so ci.yml's comments survive. ``expect`` gives how often each rewritten text must
    appear (``REAL_COUNTS`` for today's ci.yml); a different count raises ``ShardsError``.
    """
    expect = REAL_COUNTS if expect is None else expect
    doc = yaml.safe_load(ci_text)
    jobs = full_suite_jobs(doc)
    if not any("paths" in row for job in jobs for row in doc["jobs"][job]["strategy"]["matrix"]["shard"]):
        raise ShardsError("ci.yml has no shard paths to move; it is already migrated")
    lines = ci_text.splitlines(keepends=True)
    spans = _job_spans(lines)
    drop, add_after, comments = _strip_rows(lines, spans, jobs)
    shard_job = _shard_job_values(doc, lines, spans, jobs)
    markers = [i for i, line in enumerate(lines) if line.strip() == OLD_MARKER]
    resolver_after = {}
    for marker in markers:
        mkdir = next(i for i in range(marker, 0, -1) if lines[i].strip() == MKDIR_LINE)
        if any(lines[i].lstrip().startswith("run:") for i in range(mkdir, marker)):
            raise ShardsError(f"line {marker + 1}: no mkdir line in the same run block")
        resolver_after[mkdir] = _indent(lines[mkdir])
    counts = Counter()
    out = []
    for i, line in enumerate(lines):
        if i in drop:
            continue
        if OLD_FETCH_DEPTH in line:
            counts["fetch-depth"] += 1
            line = line.replace(OLD_FETCH_DEPTH, NEW_FETCH_DEPTH)
        if line.strip() == TEST_PATHS_ENV:
            counts["env"] += 1
            if i not in shard_job:
                raise ShardsError(f"line {i + 1}: TEST_PATHS env line outside a full-suite job's own env")
            line = line.replace(TEST_PATHS_ENV, f"SHARD_JOB: {shard_job[i]}")
        if line.strip() == OLD_MARKER:
            counts["marker"] += 1
            line = line.replace(OLD_MARKER, NEW_MARKER)
        out.append(line)
        if line.strip() == COVERAGE_COMMENT:
            counts["coverage-comment"] += 1
            out.append(" " * _indent(line) + COVERAGE_NOTE + "\n")
        if i in add_after:
            out.append(add_after[i])
        if i in resolver_after:
            out += [" " * resolver_after[i] + text + "\n" for text in RESOLVER_LINES]
    for what, expected in expect.items():
        _check_count(counts[what], expected, what)
    data_text, _ = _data_text(doc, jobs, comments)
    return "".join(out), data_text


def _normalized(doc: dict, jobs: list[str], new: bool) -> dict:
    doc = copy.deepcopy(doc)
    for job in jobs:
        job_doc = doc["jobs"][job]
        for row in job_doc["strategy"]["matrix"]["shard"]:
            row.pop("full_history" if new else "paths", None)
        (job_doc.get("env") or {}).pop("SHARD_JOB" if new else "TEST_PATHS", None)
        for step in job_doc.get("steps") or []:
            if not new:
                continue
            with_ = step.get("with") or {}
            if with_.get("fetch-depth") == NEW_FETCH_DEPTH:
                with_["fetch-depth"] = OLD_FETCH_DEPTH
            if isinstance(step.get("run"), str):
                kept = [x for x in step["run"].split("\n") if x.strip() not in RESOLVER_LINES]
                step["run"] = "\n".join(kept).replace(NEW_MARKER, OLD_MARKER)
    return doc


def equivalence(old_ci_doc: dict, new_ci_doc: dict, data: dict) -> tuple[list[str], list[str]]:
    """Compare ci.yml before and after ``migrate``: same tests per job and shard, nothing else changed.

    Returns ``(problems, notes)``. A shard whose arguments are the same set in another order is a
    note; any other difference is a problem.
    """
    problems: list[str] = []
    notes: list[str] = []
    jobs = full_suite_jobs(old_ci_doc)
    old_lists = {
        (job, row["name"]): _dedup(str(row["paths"]).split())
        for job in jobs
        for row in old_ci_doc["jobs"][job]["strategy"]["matrix"]["shard"]
    }
    for job in jobs:
        old_rows = old_ci_doc["jobs"][job]["strategy"]["matrix"]["shard"]
        new_job = (new_ci_doc.get("jobs") or {}).get(job) or {}
        new_rows = new_job.get("strategy", {}).get("matrix", {}).get("shard", [])
        if len(old_rows) != len(new_rows):
            problems.append(f"{job}: {len(old_rows)} shards before, {len(new_rows)} after")
        for row in old_rows:
            old = old_lists[(job, row["name"])]
            try:
                new = shard_paths(data, job, row["name"])
            except ShardsError as exc:
                problems.append(str(exc))
                continue
            if new == old:
                continue
            if set(new) == set(old):
                using = next((j for j in jobs if old_lists.get((j, row["name"])) == new), "?")
                notes.append(f"{job}/{row['name']}: order differs, using {using}'s")
            else:
                problems.append(f"{job}/{row['name']}: selects {new}, was {old}")
    before, after = _normalized(old_ci_doc, jobs, new=False), _normalized(new_ci_doc, jobs, new=True)
    if before != after:
        differing = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        problems.append(f"workflow differs outside the shard selections: {differing}")
    return problems, notes


def _write_stdout_lf(text: str) -> None:
    """Write ``text`` as LF-only UTF-8; Windows text-mode stdout would turn each LF into CRLF."""
    sys.stdout.flush()
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


def _migrate(ci_file: Path, shards_file: Path) -> int:
    old_text = ci_file.read_text(encoding="utf-8")
    new_text, data_text = migrate_text(old_text)
    new_doc, data = yaml.safe_load(new_text), load_text(data_text)
    problems, notes = equivalence(yaml.safe_load(old_text), new_doc, data)
    problems += validate(new_doc, data)
    for note in notes:
        print(f"note: {note}")
    for problem in problems:
        print(f"problem: {problem}")
    if problems:
        return 1
    ci_file.write_text(new_text, encoding="utf-8")
    shards_file.write_text(data_text, encoding="utf-8")
    print(f"wrote {ci_file} and {shards_file}; {len(notes)} order notes, 0 problems")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    paths = sub.add_parser("paths", help="print a shard's pytest arguments for one job")
    paths.add_argument("--job", required=True)
    paths.add_argument("--shard", required=True)
    paths.add_argument("--shards-file", default=DEFAULT_SHARDS_FILE)
    check = sub.add_parser("validate", help="check the data file against ci.yml")
    check.add_argument("--ci-file", default=DEFAULT_CI_FILE)
    check.add_argument("--shards-file", default=DEFAULT_SHARDS_FILE)
    move = sub.add_parser("migrate", help="one-time: move ci.yml's shard paths into the data file")
    move.add_argument("--ci-file", default=DEFAULT_CI_FILE)
    move.add_argument("--shards-file", default=DEFAULT_SHARDS_FILE)
    args = parser.parse_args(argv)
    try:
        if args.command == "paths":
            _write_stdout_lf(" ".join(shard_paths(load(Path(args.shards_file)), args.job, args.shard)) + "\n")
            return 0
        if args.command == "migrate":
            return _migrate(Path(args.ci_file), Path(args.shards_file))
        ci_doc = yaml.safe_load(Path(args.ci_file).read_text(encoding="utf-8"))
        problems = validate(ci_doc, load(Path(args.shards_file)))
        for problem in problems:
            print(problem)
        return 1 if problems else 0
    except (ShardsError, OSError) as exc:
        print(f"full_suite_shards: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
