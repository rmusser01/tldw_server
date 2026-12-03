"""Temporary content-free lifecycle observer for TASK-13260.278.18.83.

A report is evidence, not a gate verdict. Natural test-step/job success and the
task-specific mandatory cases must also be independently verified.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

import pytest


def identity(item):
    """Use parameter positions, never random IDs or parameter values."""
    cls = getattr(item, "cls", None)
    return {
        "file": item.nodeid.split("::", 1)[0],
        "classes": cls.__qualname__.split(".") if cls else [],
        "test": getattr(item, "originalname", None) or item.name.split("[")[0],
        "indices": dict(sorted(getattr(getattr(item, "callspec", None), "indices", {}).items())),
    }


def positive(row):
    """Require complete positive setup, call and teardown without substitution."""
    return (
        row["phases"] == {"setup": "passed", "call": "passed", "teardown": "passed"}
        and not row["wasxfail"]
        and not row["duplicatePhases"]
    )


def summarize(rows):
    """Preserve skipped and expected-failure cases as unqualified evidence."""
    counts = dict.fromkeys(("positive", "skipped", "xfailOrXpass", "incompleteOrFailed"), 0)
    for row in rows:
        phases = row["phases"]
        complete = not row["duplicatePhases"] and (
            phases == {"setup": "skipped", "teardown": "passed"}
            or (
                set(phases) == {"setup", "call", "teardown"}
                and phases["setup"] == phases["teardown"] == "passed"
                and phases["call"] in {"passed", "skipped"}
            )
        )
        if not complete:
            kind = "incompleteOrFailed"
        elif row["wasxfail"]:
            kind = "xfailOrXpass"
        else:
            kind = "positive" if positive(row) else "skipped"
        counts[kind] += 1
    return {"selected": len(rows), **counts}


def source_hashes(root, paths):
    """Hash committed source paths supplied by git, excluding generated caches."""
    return {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}


class Observer:
    """Observe the existing pytest lifecycle without changing items or fixtures."""

    def __init__(self):
        self.rows = {}
        self.collection_nonpositive = []

    def pytest_configure(self, config):
        self.timeout = float(config.getini("timeout"))
        self.timeout_method = config.getini("timeout_method")
        if self.timeout != 300:
            raise pytest.UsageError("Qualification must retain the configured 300-second case limit")

    def pytest_collection_finish(self, session):
        for item in session.items:
            self.rows[item.nodeid] = {
                **identity(item),
                "phases": {},
                "wasxfail": False,
                "duplicatePhases": False,
                "officialFixtures": [],
                "postgresMarked": any(item.get_closest_marker(m) for m in ("postgres", "pg_jobs")),
            }
        self.selected = len(session.items)

    def pytest_collectreport(self, report):
        if report.outcome != "passed":
            self.collection_nonpositive.append(report.outcome)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        outcome = yield
        row = self.rows.get(request.node.nodeid)
        if (
            outcome.excinfo is None
            and row is not None
            and fixturedef.argname in {"pg_temp_db", "pg_database_config", "isolated_test_environment", "jobs_pg_dsn"}
        ):
            row["officialFixtures"].append({"name": fixturedef.argname, "module": fixturedef.func.__module__})

    def pytest_runtest_logreport(self, report):
        row = self.rows[report.nodeid]
        row["duplicatePhases"] |= report.when in row["phases"]
        row["phases"][report.when] = report.outcome
        row["wasxfail"] |= hasattr(report, "wasxfail")
        if report.skipped:
            row["skipPhase"] = report.when
            reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
            row["skipReasonSHA"] = hashlib.sha256(str(reason).encode()).hexdigest()


def main():
    """Run one reviewed scope and write evidence only after pytest returns."""
    root = Path.cwd().resolve()
    group = os.environ["UAT_GROUP"]
    manifest = json.loads((root / "Helper_Scripts/ci/uat_remaining_scopes.json").read_text())
    scope = manifest[group]
    if platform.system() != scope["platform"] or list(sys.version_info[:2]) != scope["python"]:
        raise SystemExit("Native platform/Python differs from reviewed scope")
    paths = Path(os.environ["UAT_SOURCE_LIST"]).read_bytes().decode().split("\0")
    paths = sorted(
        path
        for path in paths
        if path and (path.endswith((".py", ".yml", ".yaml", ".toml", ".json", ".sql")) or path == "uv.lock")
    )
    if not paths or any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths):
        raise SystemExit("Invalid committed-source inventory")
    before = source_hashes(root, paths)
    observer = Observer()
    started = time.monotonic()
    method = "thread" if platform.system() == "Windows" else "signal"
    args = [
        "-q",
        "--disable-warnings",
        "-p",
        "pytest_asyncio.plugin",
        "-p",
        "pytest_timeout",
        "-o",
        f"timeout_method={method}",
        "--durations=25",
        *scope["modules"],
    ]
    status = int(pytest.main(args, plugins=[observer]))
    rows = list(observer.rows.values())
    identities = [
        json.dumps({k: row[k] for k in ("file", "classes", "test", "indices")}, sort_keys=True) for row in rows
    ]
    report = {
        "group": group,
        "base": "cd42402a6ac4b5824b1b9c1fc9c426b68d0404fe",
        "head": os.environ["GITHUB_SHA"],
        "run": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "event": os.environ["GITHUB_EVENT_NAME"],
        "platform": platform.system(),
        "python": platform.python_version(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("pytest", "pytest-timeout", "pytest-asyncio", "fastapi", "pydantic")
        },
        "args": args,
        "sourceHashes": before,
        "sourceUnchanged": before == source_hashes(root, paths),
        "expectedFiles": sorted(scope["modules"]),
        "files": sorted({row["file"] for row in rows}),
        "collected": getattr(observer, "selected", 0),
        "uniqueIdentities": len(set(identities)),
        "collectionNonpositive": observer.collection_nonpositive,
        "pytestReturned": True,
        "pytestExit": status,
        "elapsedSeconds": round(time.monotonic() - started, 3),
        "defaultTimeout": observer.timeout,
        "timeoutMethod": observer.timeout_method,
        "cases": rows,
        "counts": summarize(rows),
        "postgresRequired": os.environ.get("TLDW_TEST_POSTGRES_REQUIRED"),
        "dockerFallbackDisabled": os.environ.get("TLDW_TEST_NO_DOCKER"),
    }
    Path(os.environ["UAT_REPORT"]).write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("group", "pytestExit", "counts", "elapsedSeconds")}))
    inventory_ok = (
        report["sourceUnchanged"]
        and report["files"] == report["expectedFiles"]
        and report["uniqueIdentities"] == report["collected"] == len(rows)
        and bool(rows)
        and not report["collectionNonpositive"]
        and report["counts"]["incompleteOrFailed"] == 0
        and not any(row["duplicatePhases"] for row in rows)
    )
    return status if status else (0 if inventory_ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())
