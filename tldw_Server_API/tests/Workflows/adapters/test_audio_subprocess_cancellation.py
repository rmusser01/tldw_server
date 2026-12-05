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
async def slow_ffmpeg(tmp_path, monkeypatch):
    """An "ffmpeg" that writes its pid, then runs until it is killed."""
    pid_file = tmp_path / "ffmpeg.pid"
    script = tmp_path / "ffmpeg.py"
    script.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    processes: list[asyncio.subprocess.Process] = []
    create_subprocess_exec = asyncio.create_subprocess_exec

    async def spawn(*cmd, **kwargs):
        if not cmd or cmd[0] != str(script):
            pytest.fail("Unexpected executable in the ffmpeg cancellation fixture")
        proc = await create_subprocess_exec(sys.executable, str(script), str(pid_file), *cmd[1:], **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr("shutil.which", lambda name: str(script) if name == "ffmpeg" else None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    try:
        yield pid_file, processes
    finally:
        for proc in processes:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            await proc.communicate()


async def _cancel_once_ffmpeg_runs(
    step, sentinel: tuple[Path, list[asyncio.subprocess.Process]]
) -> asyncio.subprocess.Process:
    """Cancel the step with its owned ffmpeg alive, returning the real child before fixture cleanup."""
    pid_file, processes = sentinel
    task = asyncio.create_task(step)
    try:
        for _ in range(500):
            if len(processes) == 1 and pid_file.exists() and pid_file.read_text().strip():
                break
            if task.done():
                await task
                pytest.fail("The step finished before its ffmpeg reached readiness")
            await asyncio.sleep(0.01)
        else:
            pytest.fail("The ffmpeg child did not reach readiness within the existing poll")
        (proc,) = processes
        if task.done() or proc.returncode is not None or proc.pid != int(pid_file.read_text()):
            pytest.fail("Cancellation requires the pending step and its ready, live ffmpeg child")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return proc
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_a_cancelled_multi_voice_tts_step_kills_its_ffmpeg(slow_ffmpeg, tmp_path) -> None:
    """On dev the cancel left ffmpeg running to its end, past the step's timeout."""
    proc = await _cancel_once_ffmpeg_runs(
        multi_voice_tts._normalize_audio(tmp_path / "in.mp3", tmp_path / "out.mp3"), slow_ffmpeg
    )

    assert proc.returncode is not None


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

    proc = await _cancel_once_ffmpeg_runs(tts_adapter.run_tts_adapter(config, {}), slow_ffmpeg)

    assert proc.returncode is not None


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
