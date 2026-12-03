"""Run the complete upgrade script with isolated external-command fixtures."""

import os
import shlex
import shutil
import subprocess  # nosec B404 - isolated whole-script subprocess contract tests
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "Helper_Scripts" / "upgrade.sh"


def _bash_executable() -> str:
    if os.name == "nt":
        for variable in ("ProgramFiles", "ProgramFiles(x86)"):
            root = os.environ.get(variable)
            if not root:
                continue
            for location in ("Git/bin/bash.exe", "Git/usr/bin/bash.exe"):
                candidate = Path(root) / location
                if candidate.is_file():
                    return str(candidate)
    bash = shutil.which("bash")
    if bash and (os.name != "nt" or not {part.casefold() for part in Path(bash).parts} & {"windowsapps", "system32"}):
        return bash
    pytest.fail("Bash is required for the isolated upgrade-script contract tests (Git Bash on Windows)")


def _write_command_stub(path: Path, source: str) -> None:
    program = path.with_suffix(".py")
    program.write_text(source, encoding="utf-8", newline="\n")
    path.write_text(
        "#!/bin/sh\nexec "
        + shlex.quote(Path(sys.executable).as_posix())
        + " "
        + shlex.quote(program.as_posix())
        + ' "$@"\n',
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(0o700)


@pytest.fixture
def upgrade_script(tmp_path):
    repository = tmp_path / "installation with spaces"
    helpers = repository / "Helper_Scripts"
    helpers.mkdir(parents=True)
    script = helpers / "upgrade.sh"
    script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    databases = repository / "Databases"
    databases.mkdir()
    (databases / "retained.txt").write_text("prior release record")
    commands = tmp_path / "commands.txt"
    tools = tmp_path / "tools with spaces"
    tools.mkdir()
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    stub = tools / "python"
    _write_command_stub(
        stub,
        f"#!{sys.executable}\n"
        + r"""import json
import os
import sys
from pathlib import Path
arguments = sys.argv[1:]
if arguments == ["-m", "Helper_Scripts.upgrade_helpers", "--json"]:
    status = int(os.environ.get("UPGRADE_PRECHECK_EXIT", "0"))
    print(json.dumps({"can_proceed": status == 0, "summary": "fixture preflight", "checks": []}))
    raise SystemExit(status)
if arguments and arguments[0] == "-c":
    print("fixture summary")
    raise SystemExit(0)
with Path(os.environ["UPGRADE_TEST_COMMANDS"]).open("a") as output:
    output.write("python " + " ".join(arguments) + "\n")
if arguments == ["-m", "Helper_Scripts.upgrade_helpers"]:
    raise SystemExit(int(os.environ.get("UPGRADE_POSTCHECK_EXIT", "0")))
if arguments == ["-m", "pip", "install", "-e", "."]:
    raise SystemExit(0)
raise SystemExit(99)
""",
    )
    git = tools / "git"
    _write_command_stub(
        git,
        f"#!{sys.executable}\n"
        + r"""import os
import sys
from pathlib import Path
arguments = sys.argv[1:]
with Path(os.environ["UPGRADE_TEST_COMMANDS"]).open("a") as output:
    output.write("git " + " ".join(arguments) + "\n")
if arguments == ["rev-parse", "--abbrev-ref", "HEAD"]:
    print("main")
elif arguments == ["rev-parse", "HEAD"]:
    print("a" * 40)
elif arguments != ["pull", "origin", "main"]:
    raise SystemExit(99)
""",
    )

    def run(*arguments, precheck=0, postcheck=0):
        environment = os.environ.copy()
        environment.update(
            PYTHON=stub.as_posix(),
            PATH=str(tools) + os.pathsep + environment.get("PATH", ""),
            TMPDIR=temporary.as_posix(),
            UPGRADE_TEST_COMMANDS=str(commands),
            UPGRADE_PRECHECK_EXIT=str(precheck),
            UPGRADE_POSTCHECK_EXIT=str(postcheck),
        )
        result = subprocess.run(  # nosec B603 - real script with isolated Git/pip fixtures
            [_bash_executable(), script.as_posix(), *arguments],
            cwd=repository,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        operations = commands.read_text().splitlines() if commands.exists() else []
        return result, operations, repository, temporary

    return run


def test_postcheck_failure_cannot_report_upgrade_success(upgrade_script):
    result, operations, _, _ = upgrade_script("--confirm-offline", postcheck=1)
    assert "python -m Helper_Scripts.upgrade_helpers" in operations  # nosec B101 - pytest actual postcheck witness
    assert result.returncode != 0  # nosec B101 - pytest failure propagation
    assert "Upgrade complete" not in result.stdout  # nosec B101 - pytest truthful status


def test_successful_code_update_keeps_migration_validation_pending(upgrade_script):
    result, operations, repository, temporary = upgrade_script("--confirm-offline")
    assert result.returncode == 0  # nosec B101 - pytest valid update positive control
    assert "git pull origin main" in operations  # nosec B101 - pytest actual update witness
    assert "migrations are pending" in result.stdout.lower()  # nosec B101 - pytest truthful startup boundary
    backups = list((repository / "Backups").glob("upgrade_*/Databases/retained.txt"))
    assert len(backups) == 1 and backups[0].read_text() == "prior release record"  # nosec B101 - pytest backup preservation
    assert not list(temporary.iterdir())  # nosec B101 - pytest own temporary cleanup


def test_mutating_upgrade_requires_stopped_writer_confirmation(upgrade_script):
    result, operations, repository, _ = upgrade_script()
    assert result.returncode != 0  # nosec B101 - pytest safety admission
    assert not operations  # nosec B101 - pytest no Git/pip before confirmation
    assert not (repository / "Backups").exists()  # nosec B101 - pytest no unsafe backup


def test_dry_run_needs_no_offline_confirmation_or_mutations(upgrade_script):
    result, operations, repository, temporary = upgrade_script("--dry-run")
    assert result.returncode == 0  # nosec B101 - pytest read-only positive control
    assert not operations  # nosec B101 - pytest no Git/pip in preflight-only mode
    assert not (repository / "Backups").exists()  # nosec B101 - pytest no backup in dry run
    assert not list(temporary.iterdir())  # nosec B101 - pytest own temporary cleanup


def test_failed_preflight_prevents_update_and_backup(upgrade_script):
    result, operations, repository, temporary = upgrade_script("--confirm-offline", precheck=1)
    assert result.returncode != 0  # nosec B101 - pytest preflight refusal
    assert not operations  # nosec B101 - pytest no Git/pip after refusal
    assert not (repository / "Backups").exists()  # nosec B101 - pytest no backup after refusal
    assert not list(temporary.iterdir())  # nosec B101 - pytest own temporary cleanup


def test_upgrade_uses_the_discovered_test_shell(upgrade_script, monkeypatch):
    """Model a host without /bin/bash; still execute the real script after lookup."""
    real_run = subprocess.run
    real_bash = _bash_executable()
    monkeypatch.setitem(globals(), "os", SimpleNamespace(name="posix", environ=os.environ, pathsep=os.pathsep))
    monkeypatch.setattr(shutil, "which", lambda program: "discovered-test-bash" if program == "bash" else None)

    def launch(arguments, **kwargs):
        if arguments[0] != "discovered-test-bash":
            raise FileNotFoundError("This host requires its discovered Bash executable")
        return real_run([real_bash, *arguments[1:]], **kwargs)

    monkeypatch.setattr(subprocess, "run", launch)
    result, operations, repository, temporary = upgrade_script("--dry-run")
    assert result.returncode == 0
    assert not operations
    assert not (repository / "Backups").exists()
    assert not list(temporary.iterdir())


def test_upgrade_fails_clearly_when_the_test_shell_is_unavailable(upgrade_script, monkeypatch):
    monkeypatch.setitem(globals(), "os", SimpleNamespace(name="posix", environ=os.environ, pathsep=os.pathsep))
    monkeypatch.setattr(shutil, "which", lambda program: None)
    with pytest.raises(pytest.fail.Exception, match="Bash is required"):
        upgrade_script("--dry-run")


def test_upgrade_prefers_installed_git_bash_over_windows_launchers(tmp_path, monkeypatch):
    program_files = tmp_path / "Program Files"
    bash = program_files / "Git" / "bin" / "bash.exe"
    bash.parent.mkdir(parents=True)
    bash.write_bytes(b"selection fixture; never executed")
    monkeypatch.setitem(globals(), "os", SimpleNamespace(name="nt", environ={"ProgramFiles": str(program_files)}))
    monkeypatch.setattr(shutil, "which", lambda program: str(tmp_path / "System32" / "bash.exe"))
    assert _bash_executable() == str(bash)


@pytest.mark.parametrize("directory", ["WindowsApps", "System32"])
def test_upgrade_rejects_windows_launchers_without_git_bash(tmp_path, monkeypatch, directory):
    monkeypatch.setitem(globals(), "os", SimpleNamespace(name="nt", environ={}))
    monkeypatch.setattr(shutil, "which", lambda program: str(tmp_path / directory / "bash.exe"))
    with pytest.raises(pytest.fail.Exception, match="Bash is required"):
        _bash_executable()


def test_upgrade_fixture_executes_checked_out_crlf_source(tmp_path, monkeypatch):
    source = tmp_path / "checked-out-upgrade.sh"
    source.write_bytes(SCRIPT.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))
    monkeypatch.setitem(globals(), "SCRIPT", source)
    run = upgrade_script.__wrapped__(tmp_path / "crlf-case")
    result, operations, repository, temporary = run("--dry-run")
    assert result.returncode == 0
    assert not operations
    assert not (repository / "Backups").exists()
    assert not list(temporary.iterdir())
