"""Unit tests for Helper_Scripts/checks/guard_python_suppressions_and_todos.py."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404 - local Git fixture only
from pathlib import Path

from Helper_Scripts.checks import guard_python_suppressions_and_todos as guard


def _git(cwd: Path, *args: str) -> str:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required for the comment guard fixtures")
    proc = subprocess.run(  # nosec B603 - fixed fixture arguments without a shell
        [git, *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "tldw_Server_API" / "app").mkdir(parents=True)
    # Seed legacy file with bare suppressions and unreferenced TODOs on base
    legacy = repo / "tldw_Server_API" / "app" / "legacy.py"
    legacy.write_text(
        "# TODO: old legacy note\n"
        "x = 1  # noqa\n"
        "y = 2  # type: ignore\n"
        "z = 3  # nosec\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_untouched_legacy_lines_do_not_fail_when_clean_lines_added(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path)
    legacy = repo / "tldw_Server_API" / "app" / "legacy.py"
    legacy.write_text(
        legacy.read_text(encoding="utf-8") + "clean_val = 42  # regular comment\n",
        encoding="utf-8",
    )
    assert guard.run_guard(repo, base_ref=base_sha) == 0


def test_noqa_requires_code_and_reason(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "tldw_Server_API" / "app" / "sample.py"

    target.write_text("import os  # noqa\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text("import os  # noqa: F401\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text("import os  # noqa: F401 -- re-exported public symbol\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 0


def test_type_ignore_requires_code_and_reason(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "tldw_Server_API" / "app" / "typed.py"

    target.write_text("x: int = 'a'  # type: ignore\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text("x: int = 'a'  # type: ignore[assignment]\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text("x: int = 'a'  # type: ignore[assignment] -- dynamic adapter payload\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text("x: int = 'a'  # type: ignore[assignment]  # dynamic adapter payload\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 0


def test_nosec_requires_explicit_bandit_rule_id(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "tldw_Server_API" / "app" / "sec.py"

    target.write_text("import subprocess  # nosec\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text("import subprocess  # nosec: B404\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 0

    target.write_text("import subprocess  # nosec B404 -- fixed arg list\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 0


def test_todo_and_fixme_require_issue_or_task_reference(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "tldw_Server_API" / "app" / "todos.py"

    target.write_text("# TODO: refactor this later\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text("# FIXME: flaky edge case\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 1

    target.write_text(
        "# TODO(TASK-16446): split helper once migration lands\n"
        "# FIXME(#4201): remove fallback path\n"
        "# TODO: align with ADR-324\n",
        encoding="utf-8",
    )
    assert guard.run_guard(repo, base_ref=base_sha) == 0


def test_string_literals_are_not_flagged_as_comments(tmp_path: Path) -> None:
    repo, base_sha = _init_repo(tmp_path)
    target = repo / "tldw_Server_API" / "app" / "strings.py"
    target.write_text(
        'DOC = "# TODO: not a comment"\n'
        'RULE = "x = 1  # noqa"\n'
        'TYPED = "y = 2  # type: ignore"\n'
        'SEC = "z = 3  # nosec"\n',
        encoding="utf-8",
    )
    assert guard.run_guard(repo, base_ref=base_sha) == 0


def test_staged_mode_checks_index_and_ignores_unstaged_worktree(tmp_path: Path) -> None:
    repo, _ = _init_repo(tmp_path)
    target = repo / "tldw_Server_API" / "app" / "staged.py"
    target.write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", str(target))
    target.write_text("x = 1  # noqa\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=None, staged=True) == 0

    _git(repo, "add", str(target))
    assert guard.run_guard(repo, base_ref=None, staged=True) == 1


def test_unreachable_base_fails_closed(tmp_path: Path) -> None:
    repo, _ = _init_repo(tmp_path)
    assert guard.run_guard(repo, base_ref="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef") != 0


def test_git_quoted_paths_check_index_and_worktree(tmp_path: Path) -> None:
    """An accented filename still receives the same added-line checks as ASCII paths."""
    repo, base_sha = _init_repo(tmp_path)
    _git(repo, "config", "core.quotePath", "true")
    target = repo / "tldw_Server_API" / "app" / "résumé.py"
    target.write_text("import os  # noqa\n", encoding="utf-8")
    _git(repo, "add", ".")
    assert guard.run_guard(repo, staged=True) == 1
    assert guard.run_guard(repo, base_ref=base_sha) == 1
    target.write_text("import os  # noqa: F401 -- public export\n", encoding="utf-8")
    assert guard.run_guard(repo, base_ref=base_sha) == 0
    assert guard.run_guard(repo, staged=True) == 1


def test_hosted_pre_commit_checks_committed_changes_with_clean_index(tmp_path, monkeypatch):
    repo, base = _init_repo(tmp_path)
    source = repo / "tldw_Server_API" / "app" / "proposal.py"
    source.write_text("value = 2  # TODO: verify before merge\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "proposal")
    monkeypatch.chdir(repo)
    monkeypatch.delenv("PRE_COMMIT_FROM_REF", raising=False)
    monkeypatch.delenv("PRE_COMMIT_TO_REF", raising=False)
    assert guard.main(["--staged"]) == 0
    monkeypatch.setenv("PRE_COMMIT_FROM_REF", base)
    monkeypatch.setenv("PRE_COMMIT_TO_REF", _git(repo, "rev-parse", "HEAD"))
    assert guard.main(["--staged"]) == 1
    source.write_text("value = 2  # TODO: TASK-16558 verify before merge\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "track the work")
    assert guard.main(["--staged"]) == 1  # The ref still selects the first commit.
    monkeypatch.setenv("PRE_COMMIT_TO_REF", _git(repo, "rev-parse", "HEAD"))
    assert guard.main(["--staged"]) == 0
    monkeypatch.delenv("PRE_COMMIT_TO_REF")
    assert guard.main(["--staged"]) == 2
