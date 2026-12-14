"""Check workflow audio against the published catalog, real containers and child processes."""

import asyncio
import contextlib
import json
import shutil
import sys
import wave
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import jsonschema
import psutil
import pytest

from tldw_Server_API.app.core.Workflows import subprocess_utils
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.audio import processing

pytestmark = pytest.mark.asyncio


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Provide one-second mono files with names that need URI decoding."""
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(processing, "resolve_artifacts_dir", lambda _: tmp_path / "outputs")
    paths = [tmp_path / name for name in ("first clip.wav", "user's.wav", "third.wav")]
    for path in paths:
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 48000, 0, "NONE", ""))
            audio.writeframes(bytes(96000))
    return paths


async def _dispatch(step: str, sources: list[Path], **options: Any) -> dict[str, Any]:
    """Apply published audio settings exactly as catalog-driven clients do."""
    name = f"audio_{step}"
    raw = {"files": [p.as_uri() for p in sources]} if step in {"concat", "mix"} else {"file_uri": sources[0].as_uri()}
    raw.update(options)
    schema = next(
        spec["config_schema"] for group in registry.get_catalog().values() for spec in group if spec["name"] == name
    )
    jsonschema.validate(raw, schema)
    model = registry.get_spec(name).config_model
    return await registry.get_adapter(name)(model.model_validate(raw).model_dump(), {"user_id": 21})


@pytest.mark.unit
@pytest.mark.parametrize(
    "step,options,flags",
    [
        ("normalize", {"target_lufs": -19, "true_peak_dbfs": -2, "lra": 9}, ["I=-19", "TP=-2", "LRA=9"]),
        ("trim", {"start_ms": 25, "duration_ms": 750}, ["-ss 0.025", "-t 0.75"]),
        ("convert", {"sample_rate": 44100, "channels": 2, "bitrate": "128k"}, ["-ar 44100", "-ac 2", "-b:a 128k"]),
        ("extract", {"start_ms": 125, "end_ms": 900}, ["-ss 0.125", "-to 0.9", "-vn"]),
        ("concat", {"crossfade_ms": 150}, ["acrossfade=d=0.15"]),
        ("mix", {"volumes": [1.5, 0.3, 0]}, ["volume=1.5", "volume=0.3", "volume=0", "amix=inputs=3"]),
    ],
)
async def test_published_arguments(step, options, flags, sources, monkeypatch):
    """Keep selected files, filters, time units and codecs through the registry."""

    async def write(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"audio")

    runner = AsyncMock(side_effect=write)
    monkeypatch.setattr(processing, "run_checked_async", runner)
    result = await _dispatch(step, sources, output_format="flac", **options)
    assert "error" not in result
    cmd = runner.await_args.args[0]
    expected = sources if step in {"concat", "mix"} else sources[:1]
    assert [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-i"] == [str(p) for p in expected]
    assert all(flag in " ".join(cmd) for flag in flags)
    if step == "concat":
        assert " ".join(cmd).count("acrossfade") == 2
    assert "flac" in cmd
    assert Path(result["output_path"]).suffix == ".flac"
    assert Path(result["output_path"]).read_bytes() == b"audio"


@pytest.mark.unit
@pytest.mark.parametrize(
    "step,config",
    [
        ("mix", {"volumes": [1.0, "bad", 1.0]}),
        ("mix", {"volumes": [1.0]}),
        ("normalize", {"target_lufs": float("nan")}),
        ("normalize", {"true_peak_dbfs": "0,invalid"}),
        ("convert", {"channels": 9}),
        ("extract", {"output_format": "../wav"}),
        ("trim", {"file_uri": "https://example.invalid/audio.wav"}),
        ("trim", {"file_uri": "file://../outside.wav"}),
        ("concat", {"files": ["file://first.wav", "https://example.invalid/second.wav", "file://third.wav"]}),
    ],
)
async def test_invalid_options_stop_before_execution(step, config, sources, monkeypatch):
    """Reject unsafe fields before building a command even without UI validation."""
    runner = AsyncMock()
    monkeypatch.setattr(processing, "run_checked_async", runner)
    raw = {"file_uri": sources[0].as_uri(), "files": [p.as_uri() for p in sources], **config}
    result = await registry.get_adapter("audio_" + step)(raw, {})
    assert result["error"]
    runner.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.parametrize(
    "step,fmt,codec,duration,options",
    [
        ("extract", "wav", "pcm_s16le", 0.6, {"start_ms": 200, "end_ms": 800}),
        ("extract", "flac", "flac", 1, {}),
        ("extract", "aac", "aac", 1, {}),
        ("extract", "ogg", "opus", 1, {}),
        ("extract", "opus", "opus", 1, {}),
        ("extract", "mp3", "mp3", 1, {}),
        ("trim", "flac", "flac", 0.3, {"start_ms": 300, "end_ms": 600}),
        ("convert", "wav", "pcm_s16le", 1, {"sample_rate": 24000, "channels": 2}),
        ("normalize", "mp3", "mp3", 1, {}),
        ("concat", "wav", "pcm_s16le", 2.8, {"crossfade_ms": 100}),
        ("concat", "wav", "pcm_s16le", 3, {}),
        ("concat", "m4a", "aac", 3, {}),
        ("mix", "wav", "pcm_s16le", 1, {"volumes": [0.25, 0.4, 0.75]}),
    ],
)
async def test_probe_workflow_audio(step, fmt, codec, duration, options, sources):
    """Probe the actual output stream, including conversions from incompatible source codecs."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Requires FFmpeg and ffprobe")
    output = await _dispatch(step, sources, output_format=fmt, **options)
    assert "error" not in output
    probe = await subprocess_utils.run_checked_async(
        ["ffprobe", "-v", "error", "-of", "json", "-show_streams", "-show_format", output["output_path"]],
        timeout=10,
    )
    data = json.loads(probe.stdout)
    (stream,) = data["streams"]
    assert stream["codec_name"] == codec
    if fmt in {"ogg", "opus"}:
        assert data["format"]["format_name"] == "ogg"
    assert float(data["format"]["duration"]) == pytest.approx(duration, abs=0.08)
    if step == "convert":
        assert stream["sample_rate"] == "24000"
        assert stream["channels"] == 2


@pytest.mark.unit
async def test_legacy_predecessor_preserves_seconds_and_input_format(sources, monkeypatch):
    """A legacy trim step can reuse the previous step and still specify seconds."""

    async def write(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"output")

    runner = AsyncMock(side_effect=write)
    monkeypatch.setattr(processing, "run_checked_async", runner)
    result = await processing.run_audio_trim_adapter(
        {"start": "00:00:01", "duration": "1.2"}, {"prev": {"output_path": str(sources[0])}}
    )
    assert result["trimmed"]
    assert result["output_path"].endswith(".wav")
    cmd = runner.await_args.args[0]
    assert cmd[cmd.index("-ss") + 1] == "00:00:01"
    assert cmd[cmd.index("-t") + 1] == "1.2"


@pytest.mark.integration
@pytest.mark.parametrize("step", ["normalize", "concat", "trim", "convert", "extract", "mix", "timeout"])
async def test_slow_child_is_observable_and_reaped(step, sources, monkeypatch):
    """Let a heartbeat run during encoding and ensure both exits remove partial output."""
    root = sources[0].parent
    pid_file = root / "encoder.pid"
    runner = subprocess_utils.run_checked_async
    script = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[-1]).write_bytes(b'partial'); "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
        "sys.stderr.write('x'*200000); time.sleep(30)"
    )
    calls = []

    async def slow(cmd, **kwargs):
        calls.append(kwargs.copy())
        return await runner([sys.executable, "-c", script, str(pid_file), *cmd[1:]], **kwargs)

    monkeypatch.setattr(processing, "run_checked_async", slow)
    if step == "timeout":
        task = asyncio.create_task(_dispatch("concat", sources, timeout_seconds=1))
    else:
        task = asyncio.create_task(_dispatch(step, sources))
    child = None
    try:
        for _ in range(500):
            if task.done() or (pid_file.exists() and pid_file.stat().st_size):
                break
            await asyncio.sleep(0.01)
        assert not task.done()
        child = psutil.Process(int(pid_file.read_text()))
        if step == "timeout":
            assert await task == {"error": "audio_concat_error", "concatenated": False}
            assert calls[0]["timeout"] == 1
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not child.is_running()
        assert not list((root / "outputs").iterdir())
        assert calls[0]["discard_output"] is True
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if child is not None:
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
                child.wait(timeout=5)


@pytest.mark.unit
@pytest.mark.parametrize("outcome", ["failure", "cancel"])
async def test_legacy_concat_failure_cleans_staging_and_preserves_existing_file(sources, monkeypatch, outcome):
    """Avoid a leaked playlist or overwriting a previous artifact on failure."""
    import tempfile

    root = sources[0].parent
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    output = root / "previous.mp3"
    output.write_bytes(b"published")
    before = set(root.iterdir())

    async def fail(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"interrupted")
        if outcome == "cancel":
            raise asyncio.CancelledError
        raise OSError("private file details")

    monkeypatch.setattr(processing, "run_checked_async", fail)
    step = processing.run_audio_concat_adapter(
        {"output_path": str(output), "format": "mp3"}, {"prev": {"paths": [str(p) for p in sources]}}
    )
    if outcome == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await step
    else:
        assert await step == {"concatenated": False, "error": "audio_concat_error"}
    assert set(root.iterdir()) == before
    assert output.read_bytes() == b"published"


@pytest.mark.unit
@pytest.mark.parametrize("slow", [False, True])
async def test_workflow_cancellation_preserves_published_audio(sources, monkeypatch, slow):
    """A workflow cancellation can arrive during encoding or just before publication."""
    root = sources[0].parent
    output = root / "previous.mp3"
    output.write_bytes(b"published")
    started = asyncio.Event()
    finished = asyncio.Event()
    cancelled = False

    async def encode(cmd, **kwargs):
        nonlocal cancelled
        Path(cmd[-1]).write_bytes(b"replacement")
        cancelled = True
        started.set()
        try:
            if slow:
                await asyncio.Event().wait()
        finally:
            finished.set()

    monkeypatch.setattr(processing, "run_checked_async", encode)
    step = processing.run_audio_concat_adapter(
        {"output_path": str(output), "format": "mp3"},
        {"prev": {"paths": [str(p) for p in sources]}, "is_cancelled": lambda: cancelled},
    )
    result = await asyncio.wait_for(step, timeout=2)
    assert started.is_set() and finished.is_set()
    assert result == {"__status__": "cancelled"}
    assert output.read_bytes() == b"published"
    assert not list(root.glob(".encoding-*"))


@pytest.mark.unit
async def test_unavailable_config_model_stops_before_encoding(sources, monkeypatch):
    """Report missing catalog configuration like any other invalid processing options."""
    runner = AsyncMock()
    monkeypatch.setattr(processing, "run_checked_async", runner)
    monkeypatch.setattr(registry, "get_spec", lambda name: None)
    result = await processing.run_audio_concat_adapter({"files": [p.as_uri() for p in sources]}, {})
    assert result == {"error": "audio_concat_error", "concatenated": False}
    runner.assert_not_called()
