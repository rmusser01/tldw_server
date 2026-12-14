"""Atomic file publication through the standalone gateway CLI."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path

import pytest
from mcp_unified.gateway import cli
from mcp_unified.tool_use_reporting import ToolUseEvent
from mcp_unified.tool_use_reporting.sqlite import SQLiteToolUseEventStore


@pytest.fixture(params=("snapshot", "json", "jsonl"))
def export(request, tmp_path):
    """Use real persistent stores, with output isolated from the fixture databases."""
    config = tmp_path / "gateway.json"
    events = tmp_path / "events.db"
    config.write_text(
        json.dumps(
            {
                "store": {"kind": "sqlite", "sqlite_path": str(tmp_path / "gateway.db")},
                "tool_use_reporting": {"enabled": True, "store": {"kind": "sqlite", "sqlite_path": str(events)}},
            }
        ),
        encoding="utf-8",
    )
    folder = tmp_path / "out"
    folder.mkdir()
    if request.param == "snapshot":
        command = ["export-config"]
    else:

        async def seed():
            store = SQLiteToolUseEventStore(events)
            try:
                for name in ("list", "read"):
                    await store.append_event(
                        ToolUseEvent(
                            runtime_surface="gateway",
                            requested_tool_name=name,
                            effective_tool_name=name,
                            profile_id="fixture",
                            status="success",
                        )
                    )
            finally:
                await store.aclose()

        asyncio.run(seed())
        command = ["tool-events", "export", "--format", request.param]
    return [*command, "--config", str(config)], folder / request.param


@pytest.mark.parametrize("failure", ["write", "flush", "replace"])
def test_failed_publication_preserves_previous_export(export, failure, monkeypatch, capsys):
    args, output = export
    original = b"previous complete export\r\n"
    output.write_bytes(original)
    real_open = Path.open

    def faulting_open(path, mode="r", *args, **kwargs):
        stream = real_open(path, mode, *args, **kwargs)
        if output.parent in path.parents and mode[0] in "wx":
            write = stream.write

            def interrupted(data):
                write(data[:5])
                stream.flush()
                raise OSError("test interruption")

            stream.write = interrupted
        return stream

    def interrupt(*_args):
        raise OSError("test interruption")

    if failure == "write":
        monkeypatch.setattr(Path, "open", faulting_open)
    elif failure == "flush":
        monkeypatch.setattr(os, "fsync", interrupt)
    else:
        monkeypatch.setattr(os, "replace", interrupt)
    result = cli.main([*args, "--output", str(output)])
    captured = capsys.readouterr()
    assert output.read_bytes() == original
    assert list(output.parent.iterdir()) == [output]
    assert result == 2 and captured.out == ""
    error = json.loads(captured.err)
    label = "snapshot JSON" if args[0] == "export-config" else "tool event export"
    assert error == {"ok": False, "error": f"Unable to write {label}: test interruption"}


@pytest.mark.parametrize("existing", [True, False])
def test_complete_file_replaces_old_inode_and_keeps_permissions(export, existing, capsys):
    args, output = export
    control = output.parent.parent / "mode-control"
    control.write_bytes(b"")
    expected = stat.S_IMODE(control.stat().st_mode)
    if existing:
        output.write_bytes(b"old")
        output.chmod(0o600)
        expected = stat.S_IMODE(output.stat().st_mode)
        inode = output.stat().st_ino
    assert cli.main([*args, "--output", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["output"] == str(output)
    if existing:
        assert output.stat().st_ino != inode
    assert stat.S_IMODE(output.stat().st_mode) == expected
    assert list(output.parent.iterdir()) == [output]
    content = output.read_text(encoding="utf-8")
    if output.name == "snapshot":
        assert json.loads(content)["schema"] == "mcp_unified.gateway.config_snapshot"
        assert content.endswith("\n")
    else:
        rows = json.loads(content) if output.name == "json" else [json.loads(line) for line in content.splitlines()]
        assert len(rows) == 2
        assert {row["requested_tool_name"] for row in rows} == {"list", "read"}


def test_stdout_only_never_publishes_a_file(export, capsys, monkeypatch):
    args, output = export
    monkeypatch.setattr(os, "replace", lambda *_: pytest.fail("unexpected file publication"))
    assert cli.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    if output.name == "snapshot":
        assert payload["schema"] == "mcp_unified.gateway.config_snapshot"
    else:
        assert payload["format"] == output.name and len(payload["events"]) == 2
    assert not list(output.parent.iterdir())


def test_permission_copy_error_keeps_existing_bytes(export, monkeypatch, capsys):
    args, output = export
    output.write_bytes(b"last good export")

    def reject_mode(*_args):
        raise PermissionError("cannot preserve mode")

    monkeypatch.setattr(Path, "chmod", reject_mode)
    assert cli.main([*args, "--output", str(output)]) == 2
    assert "cannot preserve mode" in json.loads(capsys.readouterr().err)["error"]
    assert output.read_bytes() == b"last good export"
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.skipif(os.name != "posix", reason="POSIX link and file modes")
def test_existing_link_keeps_its_destination_and_mode(tmp_path):
    actual = tmp_path / "actual"
    actual.write_bytes(b"old")
    actual.chmod(0o640)
    link = tmp_path / "latest"
    link.symlink_to(actual.name)
    cli._write_export(link, "café")
    assert link.is_symlink()
    assert actual.read_text(encoding="utf-8") == "café"
    assert stat.S_IMODE(actual.stat().st_mode) == 0o640


def test_directory_cannot_be_replaced(tmp_path):
    with pytest.raises(OSError, match="regular file"):
        cli._write_export(tmp_path, "data")
    assert tmp_path.is_dir()
