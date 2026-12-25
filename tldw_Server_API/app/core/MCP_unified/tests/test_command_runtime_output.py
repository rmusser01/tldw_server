"""Measure command output work with local fixtures, independent of machine speed."""

from __future__ import annotations

import asyncio
import threading
import weakref
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.MCP_unified.command_runtime.adapters import (
    AdapterContext,
    PhaseOneCommandAdapters,
    _iter_spill_lines,
)
from tldw_Server_API.app.core.MCP_unified.command_runtime.executor import CommandRuntimeExecutor
from tldw_Server_API.app.core.MCP_unified.command_runtime.models import CommandSpillReference, CommandStepResult
from tldw_Server_API.app.core.MCP_unified.command_runtime.parser import parse_command
from tldw_Server_API.app.core.MCP_unified.command_runtime.presentation import present_command_execution_result
from tldw_Server_API.app.core.MCP_unified.command_runtime.registry import build_default_registry

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def _executor(tmp_path: Path, *steps: CommandStepResult, threshold: int = 65536) -> CommandRuntimeExecutor:
    """Feed a fixed sequence of responses to the real command executor."""
    backend = SimpleNamespace(execute=AsyncMock(side_effect=steps))
    return CommandRuntimeExecutor(backend=backend, spill_dir=tmp_path, spill_threshold_bytes=threshold)


@pytest.fixture
def adapters() -> PhaseOneCommandAdapters:
    """Expose only the built-in text transforms."""
    visible = build_default_registry().visible_commands(set())
    return PhaseOneCommandAdapters(AdapterContext(protocol=None, request_context=None, visible_commands=visible))


async def test_diagnostics_joined_once_in_execution_order(tmp_path, monkeypatch):
    fragments = [f"diag-{index}:" for index in range(100)]
    runtime = _executor(tmp_path, *(CommandStepResult(stderr=text) for text in fragments))
    batches = []
    combine = CommandRuntimeExecutor._combine_fragments

    def observe(self, parts):
        batches.append(list(parts))
        return combine(self, parts)

    monkeypatch.setattr(CommandRuntimeExecutor, "_combine_fragments", observe)
    result = await runtime.execute(parse_command(";".join(["emit"] * 100)))
    assert result.stderr == "".join(fragments)  # nosec B101
    assert [len(batch) for batch in batches] == [100]  # nosec B101


async def test_inline_chain_never_submits_spill_work(tmp_path, monkeypatch):
    calls = AsyncMock(wraps=asyncio.to_thread)
    monkeypatch.setattr(asyncio, "to_thread", calls)
    runtime = _executor(tmp_path, *(CommandStepResult(stdout="ok", stderr="") for _ in range(100)))
    result = await runtime.execute(parse_command(";".join(["emit"] * 100)))
    assert len(result.steps) == 100  # nosec B101
    assert calls.await_count == 0  # nosec B101


async def test_skipped_segments_and_mixed_diagnostics_keep_metadata_and_presentation(tmp_path):
    steps = [
        CommandStepResult(stderr="start", exit_code=1),
        CommandStepResult(stderr="long diagnostic"),
        CommandStepResult(stderr=b"\xffbinary"),
        CommandStepResult(stdout="done", stderr="end", exit_code=3),
    ]
    result = await _executor(tmp_path, *steps, threshold=5).execute(
        parse_command("fail && never || recover; binary || skipped; finish")
    )
    assert [step.argv[0] for step in result.steps] == ["fail", "recover", "binary", "finish"]  # nosec B101
    assert (result.exit_code, result.stdout) == (3, "done")  # nosec B101
    assert result.stderr == b"startlong diagnostic\xffbinaryend"  # nosec B101
    assert result.stderr_contains_binary and not result.stderr_is_binary  # nosec B101
    assert result.stderr_spills == [result.steps[1].stderr_spill, result.steps[2].stderr_spill]  # nosec B101
    assert result.stderr_spill is result.steps[2].stderr_spill  # nosec B101
    assert [Path(ref.path).read_bytes() for ref in result.stderr_spills] == [b"long diagnostic", b"\xffbinary"]  # nosec B101
    rendered = present_command_execution_result(result)
    assert "startend" in rendered and "[binary stderr omitted]" in rendered and "[exit:3 |" in rendered  # nosec B101


@pytest.mark.parametrize(
    ("value", "offload"),
    [
        ("abcdefgh", False),
        ("abcdefghi", True),
        ("🙂🙂", False),
        ("🙂🙂!", True),
        ("éééé", True),
        ("ééééé", True),
        (b"\xff" * 8, False),
        (b"\xff" * 9, True),
    ],
)
async def test_utf8_threshold_and_worker_dispatch(tmp_path, monkeypatch, value, offload):
    calls = AsyncMock(wraps=asyncio.to_thread)
    monkeypatch.setattr(asyncio, "to_thread", calls)
    runtime = _executor(tmp_path, CommandStepResult(stdout=value), threshold=8)
    result = await runtime.execute(parse_command("emit"))
    assert result.stdout == value  # nosec B101
    payload = value if isinstance(value, bytes) else value.encode("utf-8")
    if len(payload) > 8:
        assert result.stdout_spill.bytes_written == len(payload)  # nosec B101
        assert Path(result.stdout_spill.path).read_bytes() == payload  # nosec B101
    else:
        assert result.stdout_spill is None  # nosec B101
    assert calls.await_count == int(offload)  # nosec B101


async def test_aborted_binary_pipe_still_forces_small_diagnostic_to_disk(tmp_path, monkeypatch):
    calls = AsyncMock(wraps=asyncio.to_thread)
    monkeypatch.setattr(asyncio, "to_thread", calls)
    runtime = _executor(tmp_path, CommandStepResult(stdout=b"\xff", stderr=b"\xfe"))
    result = await runtime.execute(parse_command("emit | never"))
    assert result.exit_code == 1 and result.stderr_contains_binary  # nosec B101
    assert Path(result.stderr_spill.path).read_bytes() == b"\xfe"  # nosec B101
    assert calls.await_count == 1  # nosec B101


async def test_invalid_utf8_text_still_fails_strict_encoding(tmp_path):
    runtime = _executor(tmp_path, CommandStepResult(stdout="\ud800"))
    with pytest.raises(UnicodeEncodeError):
        await runtime.execute(parse_command("emit"))


@pytest.mark.parametrize(
    ("command", "count", "visits", "expected"),
    [
        ("head", 1, 1, "0\n"),
        ("tail", 2, 10000, "9998\n9999\n"),
        ("head", 0, 0, ""),
        ("tail", 0, 0, ""),
    ],
)
async def test_spilled_lines_consumed_once_off_loop_and_bounded(
    tmp_path,
    adapters,
    monkeypatch,
    command,
    count,
    visits,
    expected,
):
    class Line(str):
        """Track how many yielded lines remain reachable during the scan."""

    loop_thread = threading.get_ident()
    ref = CommandSpillReference(path=str(tmp_path / "virtual"), bytes_written=80000)
    alive = weakref.WeakSet()
    consumed = 0
    peak = 0

    def lines(stdin):
        nonlocal consumed, peak
        assert stdin is ref and threading.get_ident() != loop_thread  # nosec B101
        for number in range(10000):
            consumed += 1
            line = Line(f"{number}\n")
            alive.add(line)
            peak = max(peak, len(alive))
            yield line

    monkeypatch.setattr(PhaseOneCommandAdapters, "_iter_stdin_lines", staticmethod(lines))
    result = await adapters.execute([command, str(count)], ref)
    assert result == CommandStepResult(stdout=expected)  # nosec B101
    assert consumed == visits  # nosec B101
    assert peak <= count + 1  # nosec B101


@pytest.mark.parametrize("command", ["head", "tail"])
@pytest.mark.parametrize("text", ["", "single", "é\r\n猫\r\n\r\n", "one\rtwo\n\n", "a\u2028b\x85c\vd\f", "α\nβ\n"])
async def test_spilled_and_inline_line_slices_agree(tmp_path, adapters, command, text):
    path = tmp_path / "output"
    path.write_bytes(text.encode())
    ref = CommandSpillReference(path=str(path), bytes_written=path.stat().st_size)
    lines = text.splitlines(keepends=True)
    for count in (0, 1, 2, 10, 10**30):
        argv = [command, str(count)]
        expected = lines[:count] if command == "head" else (lines[-count:] if count else [])
        inline = await adapters.execute(argv, text)
        spilled = await adapters.execute(argv, ref)
        assert inline == spilled == CommandStepResult(stdout="".join(expected))  # nosec B101


async def test_unicode_only_line_breaks_do_not_force_head_to_read_entire_spill(tmp_path, adapters, monkeypatch):
    """An iterator over physical CR/LF lines alone would read this whole file."""
    path = tmp_path / "unicode.txt"
    payload = ("雪\u2028" * 100_000).encode()
    path.write_bytes(payload)
    ref = CommandSpillReference(path=str(path), bytes_written=len(payload))
    original_open = Path.open
    positions = []

    @contextmanager
    def observe(file, *args, **kwargs):
        with original_open(file, *args, **kwargs) as handle:
            try:
                yield handle
            finally:
                positions.append(handle.buffer.tell())

    # Other threads, such as the log writer, open their own files meanwhile.
    monkeypatch.setattr(Path, "open", lambda file, *a, **k: (observe if file == path else original_open)(file, *a, **k))
    result = await adapters.execute(["head", "1"], ref)
    assert result.stdout == "雪\u2028"  # nosec B101
    assert len(positions) == 1 and 0 < positions[0] < len(payload)  # nosec B101


@pytest.mark.parametrize("ending", ["\r\n", "\r", "\n", "\x85", "\u2028", "\u2029", ""])
async def test_long_line_break_at_buffer_boundary(tmp_path, adapters, ending):
    first = "x" * 8191 + ending
    second = "y" * 17000 + "\n"
    path = tmp_path / "long.txt"
    path.write_bytes((first + second).encode())
    ref = CommandSpillReference(path=str(path), bytes_written=path.stat().st_size)
    head = await adapters.execute(["head", "1"], ref)
    tail = await adapters.execute(["tail", "1"], ref)
    assert head.stdout == (first if ending else first + second)  # nosec B101
    assert tail.stdout == (second if ending else first + second)  # nosec B101


@given(
    text=st.text(alphabet="a😃β\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029", max_size=200),
    size=st.integers(min_value=1, max_value=10),
)
async def test_incremental_split_matches_python_at_arbitrary_boundaries(text, size):
    class ShortReads(StringIO):
        def read(self, n=-1):
            return super().read(min(n, size))

    assert list(_iter_spill_lines(ShortReads(text))) == text.splitlines(keepends=True)  # nosec B101


@pytest.mark.parametrize("command", ["head", "tail"])
async def test_zero_negative_and_invalid_counts_do_not_open_spill(tmp_path, adapters, command, monkeypatch):
    ref = CommandSpillReference(path=str(tmp_path / "unused"), bytes_written=5)
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("unexpected file access"))
    for count in ("-1", "0"):
        assert await adapters.execute([command, count], ref) == CommandStepResult()  # nosec B101
    error = await adapters.execute([command, "oops"], ref)
    assert error == CommandStepResult(stderr=f"usage: {command} [count]", exit_code=2)  # nosec B101


async def test_grep_spill_preserves_existing_universal_newline_behavior(tmp_path, adapters):
    path = tmp_path / "other-transform"
    path.write_bytes(b"match\r\nmiss\r")
    ref = CommandSpillReference(path=str(path), bytes_written=path.stat().st_size)
    result = await adapters.execute(["grep", "match"], ref)
    assert result.stdout == "match\n"  # nosec B101
