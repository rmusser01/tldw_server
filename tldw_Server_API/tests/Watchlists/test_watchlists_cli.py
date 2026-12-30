"""Unit tests for watchlists CLI wrapper commands."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import tldw_Server_API
from tldw_Server_API.cli.commands import watchlists_audio_smoke as smoke
from tldw_Server_API.cli.commands.watchlists import _resolve_audio_smoke_script_path, watchlists_group


def test_audio_smoke_passes_through_args_and_uses_default_python(tmp_path: Path):
    runner = CliRunner()
    script_path = tmp_path / "watchlists_audio_smoke.py"
    script_path.write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")

    with (
        patch(
            "tldw_Server_API.cli.commands.watchlists._resolve_audio_smoke_script_path",
            return_value=script_path,
        ),
        patch(
            "tldw_Server_API.cli.commands.watchlists.subprocess.run",
            return_value=MagicMock(returncode=0),
        ) as mock_run,
    ):
        result = runner.invoke(
            watchlists_group,
            [
                "audio-smoke",
                "--base-url",
                "http://127.0.0.1:8000",
                "--require-download",
            ],
        )

    assert result.exit_code == 0
    cmd = mock_run.call_args.args[0]
    assert cmd[0] == sys.executable
    assert cmd[1] == str(script_path)
    assert cmd[2:] == ["--base-url", "http://127.0.0.1:8000", "--require-download"]


def test_audio_smoke_honors_python_bin_and_nonzero_exit(tmp_path: Path):
    runner = CliRunner()
    script_path = tmp_path / "watchlists_audio_smoke.py"
    script_path.write_text("print('ok')\n", encoding="utf-8")
    py_bin = tmp_path / "py"
    py_bin.write_text("", encoding="utf-8")

    with (
        patch(
            "tldw_Server_API.cli.commands.watchlists._resolve_audio_smoke_script_path",
            return_value=script_path,
        ),
        patch(
            "tldw_Server_API.cli.commands.watchlists.subprocess.run",
            return_value=MagicMock(returncode=3),
        ) as mock_run,
    ):
        result = runner.invoke(
            watchlists_group,
            ["audio-smoke", "--python-bin", str(py_bin), "--audio-poll-attempts", "2"],
        )

    assert result.exit_code == 3
    cmd = mock_run.call_args.args[0]
    assert cmd[0] == str(py_bin)
    assert cmd[1] == str(script_path)
    assert cmd[2:] == ["--audio-poll-attempts", "2"]


def test_audio_smoke_fails_when_script_is_missing(tmp_path: Path):
    runner = CliRunner()
    missing_script = tmp_path / "missing_script.py"

    with patch(
        "tldw_Server_API.cli.commands.watchlists._resolve_audio_smoke_script_path",
        return_value=missing_script,
    ):
        result = runner.invoke(watchlists_group, ["audio-smoke"])

    assert result.exit_code == 1
    assert "Audio smoke script not found" in result.output


def test_audio_smoke_helper_is_part_of_the_installed_package() -> None:
    """The selected Python runs a script shipped alongside the CLI, including outside a checkout."""
    path = _resolve_audio_smoke_script_path()
    assert path.is_file()
    assert path.is_relative_to(Path(tldw_Server_API.__file__).parent)


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("created", [True, False])
def test_smoke_cleanup_preserves_result(keep: bool, created: bool) -> None:
    """Retaining resources must not turn a rejected run into a passing smoke test."""
    replies = [
        (200, {"id": 11}, ""),
        (200, {"id": 22}, ""),
        (200, {"id": 33}, "") if created else (503, None, "unavailable"),
        (200, {"id": 44, "metadata": {"audio_briefing_task_id": "audio"}}, ""),
        (200, {"stats": {"audio_briefing_task_id": "audio"}}, ""),
        (200, {"task_id": "audio", "status": "completed", "download_url": "/audio"}, ""),
    ]
    with (
        patch.object(smoke, "_request_json", side_effect=replies),
        patch.object(smoke, "_best_effort_delete") as delete,
    ):
        result = smoke.main(["--keep-resources"] if keep else [])
    assert result == (0 if created else 1)
    assert [call.kwargs["path"] for call in delete.call_args_list] == (
        [] if keep else ["/api/v1/watchlists/jobs/22", "/api/v1/watchlists/sources/11"]
    )


def test_keep_resources_preserves_unexpected_failure() -> None:
    """The cleanup policy must not swallow an exception."""
    with patch.object(smoke, "_request_json", side_effect=RuntimeError("interrupted")):
        with pytest.raises(RuntimeError, match="interrupted"):
            smoke.main(["--keep-resources"])


def test_smoke_reports_unparseable_response_without_losing_status() -> None:
    """Keep a diagnostic for a non-JSON body, even with broken UTF-8."""
    with patch.object(smoke, "urlopen") as open_url:
        response = open_url.return_value.__enter__.return_value
        response.getcode.return_value = 200
        response.read.return_value = b"unexpected \xff"
        result = smoke._request_json(base_url="https://example.test", method="GET", path="/", headers={}, timeout=1)
    assert result == (200, None, "unexpected \ufffd")


def test_smoke_reports_timeout_without_claiming_an_http_response() -> None:
    """A transport exception must not look like an accepted request."""
    with patch.object(smoke, "urlopen", side_effect=TimeoutError("timed out")):
        result = smoke._request_json(base_url="https://example.test", method="GET", path="/", headers={}, timeout=1)
    assert result == (0, None, "Request error: timed out")
