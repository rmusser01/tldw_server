"""A cancelled tts or multi_voice_tts step kills the ffmpeg it started (TASK-13887)."""

import ast
import asyncio
import contextlib
import sys
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Workflows.adapters.audio import multi_voice_tts
from tldw_Server_API.app.core.Workflows.adapters.audio import tts as tts_adapter

pytestmark = pytest.mark.unit

_ADAPTERS_DIR = Path(tts_adapter.__file__).resolve().parents[1]


@pytest.fixture
async def slow_ffmpeg(monkeypatch):
    """Start a real, long-running Python child in place of ffmpeg."""
    started = asyncio.get_running_loop().create_future()
    spawn = asyncio.create_subprocess_exec

    async def spawn_with_standin(executable, *args, **kwargs):
        if executable != "ffmpeg":
            return await spawn(executable, *args, **kwargs)
        process = await spawn(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
        started.set_result(process)
        return process

    monkeypatch.setattr("shutil.which", lambda name: "ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_with_standin)
    yield started
    if started.done():
        process = started.result()
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()


async def _cancel_once_ffmpeg_runs(
    step, started: asyncio.Future[asyncio.subprocess.Process]
) -> asyncio.subprocess.Process:
    """Cancel the step when its child has started and return the process handle."""
    task = asyncio.create_task(step)
    try:
        process = await asyncio.wait_for(asyncio.shield(started), timeout=10)
        assert process.returncode is None
        return process
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_a_cancelled_multi_voice_tts_step_kills_its_ffmpeg(slow_ffmpeg, tmp_path) -> None:
    """On dev the cancel left ffmpeg running to its end, past the step's timeout."""
    process = await _cancel_once_ffmpeg_runs(
        multi_voice_tts._normalize_audio(tmp_path / "in.mp3", tmp_path / "out.mp3"), slow_ffmpeg
    )

    assert process.returncode is not None


async def test_a_cancelled_tts_step_kills_its_ffmpeg(slow_ffmpeg, tmp_path, monkeypatch) -> None:
    """On dev the cancel during post-process normalization left ffmpeg running."""
    monkeypatch.chdir(tmp_path)

    class _Speech:
        async def generate_speech(self, _request, provider=None, **_kwargs):  # noqa: ARG002
            yield b"audio"

    async def _service():
        return _Speech()

    monkeypatch.setattr(tts_adapter, "get_tts_service_v2", _service)
    config = {
        "input": "Hello",
        "model": "kokoro",
        "voice": "af_heart",
        "response_format": "mp3",
        "post_process": {"normalize": True},
    }

    process = await _cancel_once_ffmpeg_runs(tts_adapter.run_tts_adapter(config, {}), slow_ffmpeg)

    assert process.returncode is not None


_SPAWNS = {"create_subprocess_exec", "create_subprocess_shell", "subprocess_exec", "subprocess_shell"}


def _spawns_directly(node: ast.AST) -> bool:
    """``asyncio.create_subprocess_exec(...)``, ``loop.subprocess_exec(...)``, or ``from asyncio import create_subprocess_exec``."""
    if isinstance(node, ast.Attribute):
        return node.attr in _SPAWNS
    return isinstance(node, ast.ImportFrom) and any(alias.name in _SPAWNS for alias in node.names)


def test_workflow_adapters_start_commands_only_through_subprocess_utils() -> None:
    """run_checked_async kills and reaps its child on cancel; a direct asyncio spawn does not (dev: 8 sites)."""
    direct = [
        f"{path.relative_to(_ADAPTERS_DIR)}:{node.lineno}"
        for path in sorted(_ADAPTERS_DIR.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if _spawns_directly(node)
    ]

    assert direct == []
