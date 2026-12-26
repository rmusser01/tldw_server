"""Regression test for PR #4695: wizard init tests stay isolated when nvidia-smi exists."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tldw_Server_API.cli.wizard import cli as wizard_cli
from tldw_Server_API.tests.wizard.cli_runner import CliRunner


def test_init_with_patched_subprocess_is_isolated_from_host_nvidia_smi(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    env_path = tmp_path / "custom.env"
    env_path.write_text(
        "AUTH_MODE=multi_user\nDATABASE_URL=postgresql://custom_user:secret@localhost:5432/custom_db\n",
        encoding="utf-8",
    )
    cmds: list[list[str]] = []

    def fake_run(cmd, *, check, env=None, stdout=None, stderr=None):
        assert check is False
        assert env is not None
        cmds.append(list(cmd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(wizard_cli.subprocess, "run", fake_run)

    result = CliRunner().invoke(
        wizard_cli.app,
        ["init", "--env-file", str(env_path), "--yes", "--no-format", "--json"],
    )

    assert result.exit_code == 0, result.output
    assert len(cmds) == 1
    assert "nvidia-smi" not in " ".join(cmds[0])
