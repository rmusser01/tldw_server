"""Self-test for Helper_Scripts/checks/move_check.py (TASK-13950.26 D12)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[3] / "Helper_Scripts" / "checks" / "move_check.py"

SRC = '''from consts import LIMIT


async def work(a, b):
    count = 0

    def bump():
        nonlocal count
        count += 1

    bump()
    return a + b + count + LIMIT
'''


def _run(repo: Path, dst_text: str) -> subprocess.CompletedProcess:
    (repo / "dst.py").write_text(dst_text)
    spec = repo / "spec.json"
    spec.write_text(json.dumps([{"src": "src.py", "at": "work", "dst": "dst.py", "fn": "work"}]))
    return subprocess.run(
        [sys.executable, str(SCRIPT), "HEAD", str(spec)], cwd=repo, capture_output=True, text=True
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src.py").write_text(SRC)
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "src.py"],
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "base"],
    ):
        subprocess.run(cmd, cwd=tmp_path, check=True)
    return tmp_path


def test_identical_copy_passes(repo):
    out = _run(repo, SRC)
    assert out.returncode == 0, out.stdout
    assert out.stdout.startswith("OK")


VARIANTS = {
    "async-to-sync": (SRC.replace("async def", "def"), "SIG type"),
    "added-default": (SRC.replace("(a, b)", "(a, b=1)"), "SIG args"),
    "added-decorator": (SRC.replace("async def work", "@staticmethod\nasync def work"), "SIG decorators"),
    "module-name-rebound": (SRC.replace("from consts import LIMIT", "LIMIT = 4"), "BIND"),
    "renamed-free-variable": (SRC.replace("a + b + count", "a + b + count2").replace("count = 0", "count2 = 0"), "BODY"),
    "dropped-nonlocal": (SRC.replace("        nonlocal count\n", ""), "BODY"),
}


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_seeded_variant_fails(repo, variant):
    dst, expect = VARIANTS[variant]
    out = _run(repo, dst)
    assert out.returncode == 1, out.stdout
    assert expect in out.stdout


SPAN_SRC = '''from m import log


def old(err):
    log(err)
    raise err
'''
SPAN_DST = '''from m import log


async def new(err):
    try:
        log(err)
        raise err
    finally:
        {final}
'''


def _run_span(repo: Path, dst_text: str) -> subprocess.CompletedProcess:
    (repo / "src.py").write_text(SPAN_SRC)
    subprocess.run(["git", "add", "src.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "span"],
        cwd=repo,
        check=True,
    )
    (repo / "dst.py").write_text(dst_text)
    spec = repo / "spec.json"
    spec.write_text(json.dumps([{"src": "src.py", "at": [5, 6], "dst": "dst.py", "fn": "new", "try_body": True}]))
    return subprocess.run([sys.executable, str(SCRIPT), "HEAD", str(spec)], cwd=repo, capture_output=True, text=True)


def test_try_body_passes_when_the_finally_only_deletes_the_parameter(repo):
    out = _run_span(repo, SPAN_DST.format(final="del err"))
    assert out.returncode == 0, out.stdout


@pytest.mark.parametrize("final", ["log(err)", "del other", "del err\n        log(err)"], ids=["call", "not-a-parameter", "extra"])
def test_try_body_fails_when_the_finally_does_anything_else(repo, final):
    out = _run_span(repo, SPAN_DST.format(final=final))
    assert out.returncode == 1, out.stdout
    assert "TRYBODY" in out.stdout
