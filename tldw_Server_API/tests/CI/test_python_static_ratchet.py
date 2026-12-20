"""Unit tests for Helper_Scripts/ci/check_python_static_ratchet.py."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404 - local Git fixture only
from pathlib import Path

from Helper_Scripts.ci import check_python_static_ratchet as ratchet


def _git(cwd: Path, *args: str) -> str:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required for the static ratchet fixtures")
    proc = subprocess.run(  # nosec B603 - fixed fixture arguments without a shell
        [git, *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path, pyproject_text: str) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "pyproject.toml").write_text(pyproject_text, encoding="utf-8")
    (repo / "tldw_Server_API" / "app").mkdir(parents=True)
    (repo / "tldw_Server_API" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "tldw_Server_API" / "app" / "__init__.py").write_text("", encoding="utf-8")
    return repo


DEFAULT_PYPROJECT = """\
[tool.ruff]
line-length = 120

[tool.ruff.lint]
select = ["F", "BLE"]

[tool.ruff.lint.per-file-ignores]
"tldw_Server_API/app/legacy_ble.py" = ["BLE001"]

[tool.mypy]
python_version = "3.12"
ignore_missing_imports = true
follow_imports = "silent"
show_error_codes = true
exclude = ["tests"]
"""


def test_ruff_new_file_clean_passes_and_dirty_fails(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    clean = repo / "tldw_Server_API" / "app" / "clean.py"
    clean.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 0

    dirty = repo / "tldw_Server_API" / "app" / "dirty.py"
    dirty.write_text("import os\n\ndef f() -> int:\n    return 1\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 1


def test_ruff_modified_legacy_file_allows_unchanged_and_blocks_new_error(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    legacy = repo / "tldw_Server_API" / "app" / "legacy.py"
    legacy.write_text("import os\n\ndef keep() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base with legacy F401")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Modify function without adding new lint violations -> must pass
    legacy.write_text("import os\n\ndef keep() -> int:\n    return 2\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 0

    # Add a second unused import (F401 count 1 -> 2) -> must fail
    legacy.write_text("import os\nimport sys\n\ndef keep() -> int:\n    return 2\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 1

    # Reduce violations (F401 count 1 -> 0) -> must pass
    legacy.write_text("def keep() -> int:\n    return 2\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 0


def test_ruff_renamed_legacy_file_preserves_baseline(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    old_file = repo / "tldw_Server_API" / "app" / "old_name.py"
    old_file.write_text("import os\n\ndef alpha() -> int:\n    return 1\n\ndef beta() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    new_file = repo / "tldw_Server_API" / "app" / "new_name.py"
    _git(repo, "mv", str(old_file), str(new_file))
    _git(repo, "commit", "-m", "rename legacy file")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 0

    # Adding a new unused import on top of the renamed file must still fail
    new_file.write_text("import os\nimport sys\n\ndef alpha() -> int:\n    return 1\n\ndef beta() -> int:\n    return 2\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 1


def test_ruff_respects_per_file_ignores_on_base_and_head(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    legacy_ble = repo / "tldw_Server_API" / "app" / "legacy_ble.py"
    legacy_ble.write_text("def safe() -> int:\n    try:\n        return 1\n    except Exception:\n        return 0\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Editing grandfathered file keeps BLE001 ignored -> pass
    legacy_ble.write_text("def safe() -> int:\n    try:\n        return 2\n    except Exception:\n        return 0\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 0

    # New non-grandfathered file with blind except -> fail BLE001
    fresh_ble = repo / "tldw_Server_API" / "app" / "fresh_ble.py"
    fresh_ble.write_text("def bad() -> int:\n    try:\n        return 1\n    except Exception:\n        return 0\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) == 1


def test_ruff_staged_mode_checks_index_and_ignores_unstaged_worktree(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    target = repo / "tldw_Server_API" / "app" / "mod.py"
    target.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")

    # Stage a clean edit, then write an unstaged unused import in worktree
    target.write_text("def ok() -> int:\n    return 2\n", encoding="utf-8")
    _git(repo, "add", str(target))
    target.write_text("import os\n\ndef ok() -> int:\n    return 2\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=None, staged=True) == 0

    # Now stage the dirty version -> must fail
    _git(repo, "add", str(target))
    assert ratchet.run_ratchet("ruff", repo, base_ref=None, staged=True) == 1


def test_mypy_new_file_and_legacy_ratchet(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    legacy = repo / "tldw_Server_API" / "app" / "typed_legacy.py"
    legacy.write_text("def bad() -> int:\n    return 'not-an-int'\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base with legacy return-value error")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Legacy file edited without adding new mypy errors -> pass
    legacy.write_text("def bad() -> int:\n    return 'still-not-an-int'\n\ndef ok(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    assert ratchet.run_ratchet("mypy", repo, base_ref=base_sha) == 0

    # Legacy file gains a second error (assignment) -> fail
    legacy.write_text("def bad() -> int:\n    x: int = 'oops'\n    return 'still-not-an-int'\n", encoding="utf-8")
    assert ratchet.run_ratchet("mypy", repo, base_ref=base_sha) == 1

    # Restore legacy file, add a brand-new file with a type error -> fail
    legacy.write_text("def bad() -> int:\n    return 'still-not-an-int'\n", encoding="utf-8")
    brand_new = repo / "tldw_Server_API" / "app" / "brand_new.py"
    brand_new.write_text("def nope() -> int:\n    return 'bad'\n", encoding="utf-8")
    assert ratchet.run_ratchet("mypy", repo, base_ref=base_sha) == 1


def test_unreachable_base_fails_closed(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")

    assert ratchet.run_ratchet("ruff", repo, base_ref="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef") != 0


def test_tool_crash_fails_closed(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, "[tool.ruff]\nnot-a-valid-key = 123\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    f = repo / "tldw_Server_API" / "app" / "x.py"
    f.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    assert ratchet.run_ratchet("ruff", repo, base_ref=base_sha) != 0


def test_mypy_compares_imported_types_from_each_revision(tmp_path: Path) -> None:
    """Imported types must survive a comment edit without hiding a new regression."""
    repo = _init_repo(tmp_path, DEFAULT_PYPROJECT)
    app = repo / "tldw_Server_API" / "app"
    provider = app / "provider.py"
    provider.write_text('answer: str = "old"\n', encoding="utf-8")
    consumer = app / "consumer.py"
    code = "from tldw_Server_API.app.provider import answer\nlegacy: int = answer\n"
    consumer.write_text(code, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "legacy cross-module type error")

    consumer.write_text(code + "# Comment only.\n", encoding="utf-8")
    assert ratchet.run_ratchet("mypy", repo, base_ref="HEAD") == 0
    consumer.write_text(code + "another: int = answer\n", encoding="utf-8")
    _git(repo, "add", ".")
    assert ratchet.run_ratchet("mypy", repo, base_ref="HEAD", staged=True) == 1
    assert ratchet.run_ratchet("mypy", repo, base_ref="HEAD") == 1
