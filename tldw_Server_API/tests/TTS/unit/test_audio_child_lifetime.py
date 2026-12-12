"""Media converter lifetime across timeout and cancellation boundaries."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.TTS import audio_utils
from tldw_Server_API.app.core.TTS.audio_converter import AudioConverter

pytestmark = pytest.mark.unit


class ControlledChild:
    """A child with independent stream EOF, exit notification and wait completion."""

    def __init__(self):
        self.returncode = None
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.started = asyncio.Event()
        self.exited = asyncio.Event()
        self.waiting = asyncio.Event()
        self.reaped = asyncio.Event()
        self.allow_reap = asyncio.Event()
        self.allow_reap.set()
        self.commands = []
        self.kills = 0

    async def launch(self, *cmd, **kwargs):
        self.commands.append(cmd)
        self.started.set()
        return self

    def finish(self, code=0):
        self.returncode = code
        self.stdout.feed_eof()
        if self.stderr is not None:
            self.stderr.feed_eof()
        self.exited.set()

    def kill(self):
        self.kills += 1
        self.finish(-9)

    async def wait(self):
        self.waiting.set()
        await self.exited.wait()
        await self.allow_reap.wait()
        self.reaped.set()
        return self.returncode

    async def communicate(self):
        """Model the old unbounded capture API for comparison."""
        stdout, stderr = await asyncio.gather(self.stdout.read(), self.stderr.read())
        await self.wait()
        return stdout, stderr


@pytest.fixture
async def child(monkeypatch, tmp_path):
    handle = ControlledChild()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", handle.launch)
    monkeypatch.setattr(audio_utils.tempfile, "tempdir", str(tmp_path))
    return handle


@pytest.mark.parametrize("limit", [float("inf"), float("nan"), "NaN", True, 10**500])
def test_nonfinite_or_invalid_deadlines_use_finite_default(limit):
    assert AudioConverter._coerce_timeout(limit) == AudioConverter.DEFAULT_SUBPROCESS_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_timeout_reaps_and_cleans_concat_inputs(child, tmp_path):
    ok = await AudioConverter.concat_audio_files(
        [tmp_path / "chapter.wav"], tmp_path / "book.wav", "wav", timeout_seconds=0.02
    )
    assert not ok and child.kills == 1 and child.reaped.is_set()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["spawn", "drain", "wait"])
async def test_cancel_m4b_reaps_started_child_and_deletes_metadata(child, tmp_path, monkeypatch, phase):
    async def duration(path, **kwargs):
        return 1.0

    release = asyncio.Event()

    async def start(*cmd, **kwargs):
        await child.launch(*cmd, **kwargs)
        await release.wait()
        return child

    monkeypatch.setattr(AudioConverter, "get_duration", duration)
    if phase == "spawn":
        monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    if phase == "wait":
        child.stdout.feed_eof()
        child.stderr.feed_eof()
    task = asyncio.create_task(
        AudioConverter.package_m4b_with_chapters(
            [tmp_path / "a.wav"],
            tmp_path / "book.m4b",
            ["chapter"],
        )
    )
    await asyncio.wait_for(child.started.wait(), 2)
    if phase == "wait":
        await asyncio.wait_for(child.waiting.wait(), 2)
    if phase == "drain":
        child.stderr.feed_data(b"diagnostics" * 10000)
        await asyncio.sleep(0)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert child.kills == 1 and child.reaped.is_set()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_repeated_cancellation_cannot_interrupt_reap(child, tmp_path):
    child.allow_reap.clear()
    task = asyncio.create_task(AudioConverter.get_duration(tmp_path / "test.wav"))
    await asyncio.wait_for(child.started.wait(), 2)
    task.cancel()
    try:
        await asyncio.wait_for(child.exited.wait(), 1)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        child.allow_reap.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert child.reaped.is_set()


@pytest.mark.asyncio
async def test_success_drains_both_pipes_and_keeps_bounded_diagnostic_tail(child):
    child.stdout.feed_data(b"head" + b"o" * 200000)
    child.stderr.feed_data(b"e" * 200000 + b'{"input_i":-23}')
    child.finish()
    code, stdout, stderr = await AudioConverter._run_subprocess(["ffprobe"])
    assert code == 0 and child.reaped.is_set() and not child.kills
    assert len(stdout) <= 65536 and stdout.startswith(b"head")
    assert len(stderr) <= 65536 and stderr.endswith(b'{"input_i":-23}')
    assert child.stdout.at_eof() and child.stderr.at_eof()


def test_sync_voice_conversion_and_probes_have_deadlines_without_captured_output(monkeypatch, tmp_path):
    calls = []

    def run(cmd, **kwargs):
        calls.append(kwargs)
        if "-version" not in cmd:
            Path(cmd[-1]).write_bytes(b"converted")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(audio_utils.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(audio_utils.subprocess, "run", run)
    processor = audio_utils.AudioProcessor()
    processor.librosa_available = False
    assert processor.convert_audio(b"source", strict=True) == b"converted"
    assert AudioConverter.check_ffmpeg_installed() and AudioConverter.check_ffprobe_installed()
    assert len(calls) == 3
    for options in calls:
        assert 0 < options["timeout"] <= 60
        assert options["stdout"] == options["stderr"] == audio_utils.subprocess.DEVNULL


@pytest.mark.asyncio
async def test_stream_error_keeps_public_failure_and_waits_for_cleanup(child, tmp_path):
    child.stderr.set_exception(OSError("failed diagnostics"))
    child.allow_reap.clear()
    task = asyncio.create_task(AudioConverter.convert_format(tmp_path / "input", tmp_path / "output", "mp3"))
    try:
        await asyncio.wait_for(child.exited.wait(), 2)
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        child.allow_reap.set()
    assert await task is False
    assert child.reaped.is_set()


@pytest.mark.asyncio
async def test_cancel_bounded_pcm_stops_child_and_closes_reservation(child, tmp_path):
    destination = tmp_path / "out.pcm"
    child.stderr = None
    task = asyncio.create_task(
        AudioConverter.convert_to_bounded_pcm16(
            tmp_path / "src.wav",
            destination,
            sample_rate=48000,
            channels=2,
            max_output_bytes=512,
        )
    )
    await asyncio.wait_for(child.started.wait(), 2)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert child.reaped.is_set() and child.kills == 1
    destination.unlink()


@pytest.mark.asyncio
async def test_large_real_child_pipes_are_drained_before_wait():
    cmd = [sys.executable, "-c", "import sys; sys.stdout.write('A'*500000); sys.stderr.write('B'*500000)"]
    code, stdout, stderr = await AudioConverter._run_subprocess(cmd, timeout_seconds=5)
    assert code == 0
    assert stdout == b"A" * 65536 and stderr == b"B" * 65536


@pytest.mark.asyncio
async def test_cancel_real_sleeping_child_waits_for_exit(monkeypatch):
    original = asyncio.create_subprocess_exec
    launched = asyncio.get_running_loop().create_future()

    async def spawn(*args, **kwargs):
        process = await original(*args, **kwargs)
        launched.set_result(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    task = asyncio.create_task(AudioConverter._run_subprocess(cmd))
    process = await asyncio.wait_for(launched, 3)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert process.returncode is not None
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
