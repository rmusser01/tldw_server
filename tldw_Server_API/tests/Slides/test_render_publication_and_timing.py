"""Native codec, publication and timing regressions for presentation render jobs."""

import json
import shutil
import subprocess  # nosec B404 - native codec integration checks
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Slides import presentation_rendering as render


def slide(manual=250, *, audio=None):
    studio = {"transition": "cut", "timing_mode": "manual", "manual_duration_ms": manual}
    if audio is not None:
        studio["audio"] = audio
    return {"order": 0, "title": "Frame", "layout": "title", "metadata": {"studio": studio}}


def render_deck(directory, slides, **kwargs):
    return render.render_presentation_video(
        presentation_id="deck",
        presentation_version=1,
        title="Deck",
        slides=slides,
        output_format=kwargs.pop("output_format", "mp4"),
        output_dir=directory,
        **kwargs,
    )


@pytest.mark.parametrize(
    "output_format,count,transition,duration,expected",
    [
        ("webm", 1, "cut", 1, {"vp9", "opus"}),
        ("webm", 2, "cut", 250, {"vp9", "opus"}),
        ("mp4", 1, "cut", 1, {"h264", "aac"}),
        ("mp4", 2, "fade", 1100, {"h264", "aac"}),
        ("webm", 2, "fade", 1100, {"vp9", "opus"}),
    ],
)
def test_native_render_output_decodes(tmp_path, monkeypatch, output_format, count, transition, duration, expected):
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("Requires local ffmpeg and ffprobe")
    encoders = subprocess.run([ffmpeg, "-encoders"], capture_output=True, check=True).stdout  # nosec B603
    required = (b"libvpx-vp9", b"libopus") if output_format == "webm" else (b"libx264", b"aac")
    if not all(codec in encoders for codec in required):
        pytest.skip("The installed FFmpeg lacks this format's encoders")
    monkeypatch.setattr(render, "_RENDER_WIDTH", 160)
    monkeypatch.setattr(render, "_RENDER_HEIGHT", 100)
    slides = [slide(duration) for _ in range(count)]
    slides[-1]["metadata"]["studio"]["transition"] = transition
    result = render_deck(tmp_path / "owner's outputs", slides, output_format=output_format)
    streams = subprocess.run(  # nosec B603 - local binary and a pytest-owned output file
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_name", "-of", "json", result.output_path],
        check=True,
        capture_output=True,
    )
    assert {s["codec_name"] for s in json.loads(streams.stdout)["streams"]} == expected
    subprocess.run([ffmpeg, "-v", "error", "-i", result.output_path, "-f", "null", "-"], check=True)  # nosec B603


@given(st.integers(min_value=1, max_value=300_000))
def test_supported_millisecond_values_survive_numeric_and_text_representation(ms):
    assert render.validate_render_duration_ms(ms) == render.validate_render_duration_ms(str(ms)) == ms
    assert render._resolve_effective_slide_duration_seconds(slide(ms), audio_duration_seconds=None) == ms / 1000


def test_preexisting_unreserved_file_never_becomes_job_output(tmp_path, monkeypatch):
    taken, available = uuid.UUID(int=7), uuid.UUID(int=8)
    other = tmp_path / f"deck-v1-{taken.hex}.mp4"
    other.write_bytes(b"an independent prior download")
    tokens = iter([taken, available])
    monkeypatch.setattr(render.uuid, "uuid4", lambda: next(tokens))
    monkeypatch.setattr(render, "_resolve_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(render, "_render_slide_frame", lambda *a, **k: None)
    monkeypatch.setattr(
        render, "_run_ffmpeg_command", lambda command, *, output_path, timeout_seconds: output_path.write_bytes(b"new")
    )
    result = render_deck(tmp_path, [slide()], job_id=1)
    assert result.output_path.read_bytes() == b"new"
    assert other.read_bytes() == b"an independent prior download"


def test_transition_offsets_keep_authored_milliseconds(tmp_path):
    paths = [tmp_path / f"slide-{i}.mp4" for i in range(3)]
    args = render._build_transition_video_command(
        ffmpeg_path="ffmpeg", video_paths=paths, effective_durations_seconds=[1.013, .018, 1],
        boundary_transitions=["fade", "fade"], output_path=tmp_path / "video.mp4", output_format="mp4",
    )
    graph = args[args.index("-filter_complex") + 1]
    assert "offset=1.013[" in graph
    assert "offset=1.031[" in graph


def test_only_x264_cut_segments_use_stillimage(tmp_path):
    def command(format_name):
        return render._build_segment_command(
            ffmpeg_path="ffmpeg",
            frame_path=tmp_path / "frame.png",
            audio_path=None,
            duration_seconds=2,
            segment_path=tmp_path / ("segment." + format_name),
            output_format=format_name,
        )

    mp4, webm = command("mp4"), command("webm")
    assert mp4[mp4.index("-tune") + 1] == "stillimage"
    assert "-tune" not in webm


@pytest.mark.parametrize(
    "studio",
    [
        {"timing_mode": "manual", "manual_duration_ms": float("nan")},
        {"timing_mode": "manual", "manual_duration_ms": "Infinity"},
        {"timing_mode": "manual", "manual_duration_ms": 10**400},
        {"audio": {"duration_ms": float("-inf")}},
        {"audio": {"duration_ms": "bad"}},
        {"audio": {"duration_ms": 300001}},
    ],
)
def test_invalid_stored_timing_stops_before_asset_or_encoder(tmp_path, monkeypatch, studio):
    def premature(*args, **kwargs):
        pytest.fail("an invalid stored duration reached an asset or encoder")

    for method in ("_resolve_ffmpeg_path", "_render_slide_frame", "_materialize_slide_audio"):
        monkeypatch.setattr(render, method, premature)
    with pytest.raises(render.PresentationRenderError) as err:
        render_deck(tmp_path, [{"metadata": {"studio": studio}}])
    assert not err.value.retryable
    assert err.value.code in {"presentation_render_duration_invalid", "presentation_render_duration_too_long"}


@pytest.mark.parametrize("duration_source", ["manual", "audio", "estimate"])
def test_known_total_budget_rejects_before_asset_work(tmp_path, monkeypatch, duration_source):
    monkeypatch.setattr(render, "MAX_RENDER_TOTAL_DURATION_SECONDS", 4)
    monkeypatch.setattr(render, "_resolve_ffmpeg_path", lambda: pytest.fail("unneeded FFmpeg"))
    monkeypatch.setattr(render, "_materialize_slide_audio", lambda *a, **k: pytest.fail("unneeded asset"))
    monkeypatch.setattr(render, "_render_slide_frame", lambda *a, **k: pytest.fail("unneeded frame"))
    slides = {
        "manual": [slide(2500)] * 2,
        "audio": [slide(audio={"duration_ms": 2500})] * 2,
        "estimate": [{"speaker_notes": "short"}] * 2,
    }
    with pytest.raises(render.PresentationRenderError, match="presentation_render_duration_too_long"):
        render_deck(tmp_path, slides[duration_source])


def test_probed_total_rejects_before_rendering_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "MAX_RENDER_TOTAL_DURATION_SECONDS", 4)
    monkeypatch.setattr(render, "_resolve_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(render, "_materialize_slide_audio", lambda *a, **k: tmp_path / "example.wav")
    monkeypatch.setattr(render, "_probe_media_duration_seconds", lambda p: 2.1)
    monkeypatch.setattr(render, "_render_slide_frame", lambda *a, **k: pytest.fail("unneeded frame"))
    monkeypatch.setattr(render, "_run_ffmpeg_command", lambda *a, **k: pytest.fail("unneeded encode"))
    with pytest.raises(render.PresentationRenderError, match="presentation_render_duration_too_long"):
        render_deck(tmp_path, [slide(audio={"asset_ref": "example"})] * 2)


def test_nonfinite_probe_uses_the_existing_timing_fallback(tmp_path, monkeypatch):
    path = tmp_path / "local.wav"
    path.touch()
    monkeypatch.setattr(render, "_resolve_ffprobe_path", lambda: "ffprobe")
    monkeypatch.setattr(render.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, b"nan"))
    assert render._probe_media_duration_seconds(path) is None


def test_independent_renders_do_not_expose_partial_output(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "_resolve_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(render, "_render_slide_frame", lambda *a, **k: None)
    partial = threading.Event()
    release = threading.Event()
    state = {"fail": False}

    def encode(command, *, output_path, timeout_seconds):
        if "concat" in command and state["fail"]:
            output_path.write_bytes(b"partial")
            partial.set()
            assert release.wait(10)
            raise render.PresentationRenderError("presentation_render_failed", retryable=True)
        output_path.write_bytes(b"complete")

    monkeypatch.setattr(render, "_run_ffmpeg_command", encode)
    first = render_deck(tmp_path, [slide()])
    state["fail"] = True
    with ThreadPoolExecutor() as pool:
        second = pool.submit(render_deck, tmp_path, [slide()])
        try:
            assert partial.wait(10)
            assert first.output_path.read_bytes() == b"complete"
            assert list(tmp_path.glob("*.mp4")) == [first.output_path]
        finally:
            release.set()
        with pytest.raises(render.PresentationRenderError):
            second.result(10)
    assert first.output_path.read_bytes() == b"complete"


@pytest.mark.parametrize("same_job", [False, True])
def test_concurrent_job_publication_keeps_winner_bytes(tmp_path, monkeypatch, same_job):
    monkeypatch.setattr(render, "_resolve_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(render, "_render_slide_frame", lambda *a, **k: None)
    barrier = threading.Barrier(2)
    thread = threading.local()

    def encode(command, *, output_path, timeout_seconds):
        output_path.write_bytes(thread.payload)
        if "concat" in command:
            barrier.wait(10)

    def run(job_id, payload):
        thread.payload = payload
        return render_deck(tmp_path, [slide()], job_id=job_id)

    monkeypatch.setattr(render, "_run_ffmpeg_command", encode)
    with ThreadPoolExecutor() as pool:
        a = pool.submit(run, 11, b"first")
        b = pool.submit(run, 11 if same_job else 12, b"second")
        left, right = a.result(15), b.result(15)
    if same_job:
        assert left.output_path == right.output_path
        assert left.byte_size == right.byte_size == len(left.output_path.read_bytes())
        assert left.output_path.read_bytes() in {b"first", b"second"}
    else:
        assert left.output_path != right.output_path
        assert [p.read_bytes() for p in (left.output_path, right.output_path)] == [b"first", b"second"]
