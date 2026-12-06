from __future__ import annotations

import json
import os
import shutil

# Subprocesses here run Git in temporary test repositories.
import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest

from tldw_Server_API.cli.wizard.cli import app
from tldw_Server_API.cli.wizard.utils import format as format_utils
from tldw_Server_API.cli.wizard.utils import git as git_utils
from tldw_Server_API.tests.wizard.cli_runner import CliRunner

runner = CliRunner()


def git(*args: str) -> None:
    executable = shutil.which("git")
    assert executable is not None
    subprocess.run([executable, *args], capture_output=True, check=True)  # nosec B603


@pytest.fixture
def repo(tmp_path, monkeypatch):
    base = tmp_path / "repo"
    base.mkdir()
    monkeypatch.chdir(base)
    git("init", "-q")
    # Other wizard tests start a process-wide log sink that writes relative to cwd.
    with Path(".git/info/exclude").open("a", encoding="utf-8") as exclude:
        exclude.write("\n/Databases/system_logs.jsonl*\n")
    return base


@pytest.fixture
def formatters(tmp_path, monkeypatch):
    """Install two deterministic formatter stand-ins outside the worktree."""
    log = tmp_path / "calls.jsonl"
    tools = {}
    for name in ("black", "ruff"):
        script = tmp_path / f"{name}.py"
        script.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            f"name = {name!r}\n"
            "args = sys.argv[1:]\n"
            "assert args[:args.index('--')] == ([] if name == 'black' else ['check', '--fix'])\n"
            "for arg in args[args.index('--') + 1:]:\n"
            "    path = Path(arg).resolve().relative_to(Path.cwd().resolve())\n"
            f"    with open({str(log)!r}, 'a', encoding='utf-8') as log:\n"
            "        print(json.dumps([name, path.as_posix()]), file=log)\n"
            "    text = path.read_text()\n"
            "    if name == 'black' and 'unformatted' in text:\n"
            "        path.write_text(text.replace('unformatted', 'formatted'))\n"
            "    if name == 'ruff' and 'bad' in text:\n"
            "        sys.exit(7)\n"
            "print('formatter chatter')\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            launcher = tmp_path / f"{name}.cmd"
            launcher.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
        else:
            launcher = script
            launcher.chmod(0o700)
        tools[name] = str(launcher)
    monkeypatch.setattr(format_utils, "_tool_path", tools.get)
    return tools, log


def test_format_targets_live_destinations_and_reports_actual_changes(repo, formatters):
    _, log = formatters
    for path in ("original.py", "gone.py", "unchanged.py"):
        Path(path).write_text(path)
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "base",
    )
    git("mv", "original.py", "new name.py")
    Path("gone.py").unlink()
    git("rm", "--cached", "unchanged.py")
    Path(".gitignore").write_text("unchanged.py\n")
    nested = Path("new dir") / "-new.pyi"
    nested.parent.mkdir()
    nested.write_text("unformatted")
    Path("-flag.py").write_text("clean")
    Path("notes.txt").write_text("unformatted")

    result = runner.invoke(app, ["format", "--json"])

    assert result.exit_code == 0, result.output
    actions = json.loads(result.output)["actions"]
    expected = {"new name.py", nested.as_posix(), "-flag.py"}
    assert set(actions["checked"]) == expected
    assert actions["formatted"] == [nested.as_posix()]
    assert "notes.txt" in actions["skipped"]
    assert sorted(json.loads(line) for line in log.read_text().splitlines()) == sorted(
        [name, path] for path in expected for name in ("black", "ruff")
    )
    assert nested.read_text() == "formatted"


@pytest.mark.skipif(os.name == "nt", reason="Git paths contain POSIX-only characters and symbolic links")
def test_format_preserves_unusual_names_and_skips_symlinks(repo, tmp_path, formatters):
    _, log = formatters
    unusual = 'quotation" -> tab\tline\n.py'
    Path(unusual).write_text("unformatted")
    outside = tmp_path / "outside.py"
    outside.write_text("unformatted")
    Path("link.py").symlink_to(outside)

    result = runner.invoke(app, ["format", "--json"])

    assert result.exit_code == 0, result.output
    actions = json.loads(result.output)["actions"]
    assert actions["formatted"] == [unusual]
    assert "link.py" in actions["skipped"]
    assert all(json.loads(line)[1] == unusual for line in log.read_text().splitlines())
    assert outside.read_text() == "unformatted"


def test_git_copy_record_consumes_source_before_next_destination(repo, monkeypatch):
    # Copy detection depends on Git configuration. Exercise its literal porcelain-v1 -z record.
    monkeypatch.setattr(
        git_utils.subprocess, "check_output", lambda *a, **kw: b"C  copy.py\0 M source.py\0?? next.py\0"
    )
    assert git_utils.changed_or_untracked_files(repo) == ["copy.py", "next.py"]


@pytest.mark.parametrize("output", ["json", "text"])
def test_format_attributes_failure_after_partial_changes(repo, formatters, output):
    Path("good.py").write_text("clean")
    Path("bad.py").write_text("unformatted bad")

    result = runner.invoke(app, ["format", *(["--json"] if output == "json" else [])])

    assert result.exit_code != 0
    if output == "json":
        payload = json.loads(result.output)
        assert payload["status"] == "error"
        actions = payload["actions"]
        assert actions["checked"] == ["good.py"]
        assert actions["formatted"] == ["bad.py"]
        assert "ruff" in str(actions["failed"]["bad.py"])
        assert "7" in str(actions["failed"]["bad.py"])
    else:
        assert "Status: error" in result.output
        assert all(word in result.output for word in ("good.py", "bad.py", "ruff", "7"))
    assert Path("bad.py").read_text() == "formatted bad"


@pytest.mark.parametrize("dry_run", [False, True])
def test_all_tools_missing_reports_skipped_files_and_error(repo, formatters, dry_run):
    tools, log = formatters
    tools.clear()
    Path("work.py").touch()

    result = runner.invoke(app, ["format", "--json", *(["--dry-run"] if dry_run else [])])

    assert result.exit_code != 0
    payload = json.loads(result.output)
    assert payload["status"] == "error"
    actions = payload["actions"]
    assert set(actions["missing_tools"]) == {"black", "ruff"}
    assert actions["skipped"] == ["work.py"]
    assert not actions["formatted"] and not actions["checked"] and not actions.get("would_format")
    assert not log.exists()


def test_optional_tool_dry_run_and_no_op(repo, formatters):
    tools, log = formatters
    del tools["black"]
    Path("work.py").write_text("clean")
    Path("README.md").touch()

    preview = runner.invoke(app, ["format", "--json", "--dry-run"])

    assert preview.exit_code == 0, preview.output
    plan = json.loads(preview.output)["actions"]
    assert plan["would_format"] == ["work.py"]
    assert plan["missing_tools"] == ["black"]
    assert plan["skipped"] == ["README.md"]
    assert not plan["formatted"] and not plan["checked"] and not log.exists()

    run = runner.invoke(app, ["format", "--json"])
    assert run.exit_code == 0, run.output
    actions = json.loads(run.output)["actions"]
    assert actions["checked"] == ["work.py"]
    assert not actions["formatted"]
    assert json.loads(log.read_text()) == ["ruff", "work.py"]


def test_no_eligible_files_succeeds_without_tools(repo, formatters):
    tools, log = formatters
    tools.clear()
    Path("README.md").touch()
    result = runner.invoke(app, ["format", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["actions"]["skipped"] == ["README.md"]
    assert not log.exists()


def test_git_status_failure_exits_nonzero_with_json_error(repo):
    (repo / ".git" / "index").write_bytes(b"broken index")
    result = runner.invoke(app, ["format", "--json"])
    assert result.exit_code != 0
    payload = json.loads(result.output)
    assert payload["status"] == "error"
    assert "git" in payload["actions"]["error"].lower()


def test_formatter_launch_error_reports_file_and_continues(repo, formatters):
    tools, log = formatters
    tools["black"] = str(repo / "missing-executable")
    Path("work.py").touch()

    result = runner.invoke(app, ["format", "--json"])

    assert result.exit_code != 0
    actions = json.loads(result.output)["actions"]
    assert "black" in str(actions["failed"]["work.py"])
    assert not actions["checked"] and not actions["formatted"]
    assert json.loads(log.read_text()) == ["ruff", "work.py"]


def test_format_from_outside_git_root_remains_a_no_op(tmp_path, monkeypatch, formatters):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["format", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["notes"] and not payload["actions"]["checked"]


def test_formatter_failure_decodes_non_utf8_and_joins_stderr_stdout(repo, tmp_path, monkeypatch):
    script = tmp_path / "noisy_ruff.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.buffer.write(b'err \\xff detail\\n')\n"
        "sys.stdout.buffer.write(b'out detail\\n')\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        launcher = tmp_path / "noisy_ruff.cmd"
        launcher.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
    else:
        launcher = script
        launcher.chmod(0o700)
    monkeypatch.setattr(format_utils, "_tool_path", lambda name: str(launcher) if name == "ruff" else None)
    Path("work.py").write_text("x = 1\n", encoding="utf-8")

    result = runner.invoke(app, ["format", "--json"])

    assert result.exit_code != 0
    payload = json.loads(result.output)
    assert payload["status"] == "error"
    failed_msgs = payload["actions"]["failed"]["work.py"]
    assert len(failed_msgs) == 1
    assert "err \ufffd detail" in failed_msgs[0]
    assert "out detail" in failed_msgs[0]
