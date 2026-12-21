"""Exercise published workflow contracts against real adapter dispatch."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import jsonschema
import pytest

from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.media import documents, ingest
from tldw_Server_API.app.core.Workflows.adapters.video import processing, subtitles

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def dispatch(step, config, *, owner=27, catalog=True):
    if catalog:
        entries = registry.get_catalog().values()
        schema = next(entry["config_schema"] for group in entries for entry in group if entry["name"] == step)
        jsonschema.validate(config, schema)
        model = registry.get_spec(step).config_model
        config = model.model_validate(config).model_dump(exclude_unset=True)
    return await registry.get_adapter(step)(config, {"user_id": owner})


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    for module in (processing, subtitles):
        monkeypatch.setattr(module, "resolve_artifacts_dir", lambda _: tmp_path / "outputs")
    for name in ("source one.mkv", "second.mp4", "page.pdf", "scan.png"):
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / "sub.srt").write_text("1\n00:00:01,500 --> 00:00:03,000\nHello\n", encoding="utf8")
    return tmp_path


@pytest.mark.parametrize(
    "step,options,suffix,flags",
    [
        (
            "video_trim",
            {"start_ms": 1500, "duration_ms": 2500, "output_format": "mov"},
            ".mov",
            {"-ss": "1.5", "-t": "2.5"},
        ),
        (
            "video_convert",
            {"output_format": "webm", "video_codec": "vp9", "audio_codec": "opus", "bitrate": "2M", "fps": 24},
            ".webm",
            {"-c:v": "libvpx-vp9", "-c:a": "opus", "-b:v": "2M", "-r": "24"},
        ),
        (
            "video_thumbnail",
            {"timestamp_ms": 1500, "format": "png", "width": 73},
            ".png",
            {"-ss": "1.5", "-vf": "scale=73:-1"},
        ),
        (
            "video_extract_frames",
            {"start_ms": 1500, "end_ms": 3000, "count": 3, "format": "webp"},
            ".webp",
            {"-ss": "1.5", "-to": "3", "-frames:v": "3"},
        ),
        ("subtitle_burn", {"output_format": "mov", "font_size": 18, "position": "top", "margin_v": 4}, ".mov", {}),
    ],
)
async def test_catalog_video_command(step, options, suffix, flags, inputs, monkeypatch):
    source = inputs / "source one.mkv"
    config = {"file_uri": source.as_uri(), **options, "input_path": "ignored-old-path"}
    spy = AsyncMock()
    if step == "subtitle_burn":
        # Exercise filter escaping even on platforms without a drive colon.
        subtitle = inputs / "sub.srt"
        if not inputs.drive:
            subtitle = subtitle.rename(inputs / "sub:titles.srt")
        config = {"video_uri": source.as_uri(), "subtitle_uri": subtitle.as_uri(), **options}
    monkeypatch.setattr(subtitles if step == "subtitle_burn" else processing, "run_checked_async", spy)
    result = await dispatch(step, config)
    assert "error" not in result
    args = spy.await_args.args[0]
    assert args[args.index("-i") + 1] == str(source)
    assert Path(args[-1]).suffix == suffix
    for key, value in flags.items():
        assert args[args.index(key) + 1] == value
    if step == "subtitle_burn":
        style = args[args.index("-vf") + 1]
        escaped = str(subtitle).replace(":", r"\:").replace("'", r"\'")
        assert style == f"subtitles='{escaped}':force_style='FontSize=18,MarginV=4,Alignment=8'"


async def test_catalog_concat_preserves_order_and_format(inputs, monkeypatch):
    files = [inputs / "second.mp4", inputs / "source one.mkv"]

    async def capture(cmd, **_):
        manifest = Path(cmd[cmd.index("-i") + 1]).read_text()
        assert manifest.splitlines() == [f"file '{path}'" for path in files]
        assert cmd[-1].endswith(".mkv")

    monkeypatch.setattr(processing, "run_checked_async", capture)
    result = await dispatch("video_concat", {"files": [p.as_uri() for p in files], "output_format": "mkv"})
    assert result["concatenated"] and result["file_count"] == 2


async def test_trim_legacy_seconds_and_explicit_milliseconds(inputs, monkeypatch):
    spy = AsyncMock()
    monkeypatch.setattr(processing, "run_checked_async", spy)
    for config in (
        {"input_path": "second.mp4", "start": "1.5"},
        {"file_uri": (inputs / "second.mp4").as_uri(), "start_ms": 1500, "start": "99"},
    ):
        assert (await dispatch("video_trim", config, catalog=False))["trimmed"]
        cmd = spy.await_args.args[0]
        assert cmd[cmd.index("-ss") + 1] == "1.5"


async def test_catalog_subtitles_call_real_stt_and_translation_adapters(inputs, monkeypatch):
    from tldw_Server_API.app.core.Chat import chat_service
    from tldw_Server_API.app.core.Workflows.adapters.audio import stt
    from tldw_Server_API.app.core.Workflows.adapters.llm import translate

    source = inputs / "source one.mkv"
    transcribe = Mock(return_value=([{"start": 1.5, "end": 3, "Text": "Hello"}], "en"))
    monkeypatch.setattr(stt, "_speech_to_text", transcribe)
    result = await dispatch(
        "subtitle_generate", {"file_uri": source.as_uri(), "model": "tiny", "format": "vtt", "word_timestamps": True}
    )
    assert "error" not in result
    assert "00:00:01.500 --> 00:00:03.000\nHello" in Path(result["subtitle_path"]).read_text()
    assert transcribe.call_args.args == (str(source),)
    assert transcribe.call_args.kwargs["whisper_model"] == "tiny"
    assert transcribe.call_args.kwargs["word_timestamps"] is True

    monkeypatch.setattr(translate, "is_test_mode", lambda: False)
    chat = AsyncMock(return_value={"choices": [{"message": {"content": "Bonjour"}}]})
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", chat)
    out = await dispatch(
        "subtitle_translate",
        {
            "file_uri": (inputs / "sub.srt").as_uri(),
            "target_language": "fr",
            "provider": "custom",
            "model": "translator",
        },
    )
    assert "error" not in out
    assert Path(out["output_path"]).read_text().splitlines() == ["1", "00:00:01,500 --> 00:00:03,000", "Bonjour"]
    assert chat.await_args.kwargs["api_provider"] == "custom"
    assert chat.await_args.kwargs["model"] == "translator"
    assert "fr" in chat.await_args.kwargs["system_message"]


async def test_catalog_pdf_and_ocr_use_selected_parser_and_document(inputs, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry as ocr_registry
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    monkeypatch.setattr(documents, "is_test_mode", lambda: False)
    pdf = Mock(return_value={"content": "parsed"})
    monkeypatch.setattr(PDF_Processing_Lib, "process_pdf", pdf)
    r = await dispatch(
        "pdf_extract",
        {"file_uri": (inputs / "page.pdf").as_uri(), "pdf_uri": "wrong.pdf", "parser": "pymupdf", "ocr_enabled": True},
    )
    assert r["text"] == "parsed"
    assert pdf.call_args.kwargs["file_input"] == b"page.pdf"
    assert pdf.call_args.kwargs["parser"] == "pymupdf"
    assert pdf.call_args.kwargs["enable_ocr"] is True
    backend = Mock()
    backend.ocr_image_structured.return_value.as_dict.return_value = {"text": "ocr", "format": "json"}
    resolve = Mock(return_value=backend)
    monkeypatch.setattr(ocr_registry, "get_backend", resolve)
    r = await dispatch(
        "ocr",
        {
            "file_uri": (inputs / "scan.png").as_uri(),
            "image_uri": "wrong.png",
            "engine": "tesseract",
            "language": "fra",
            "output_format": "json",
        },
    )
    assert r["text"] == "ocr"
    resolve.assert_called_once_with("tesseract")
    backend.ocr_image_structured.assert_called_once_with(
        b"scan.png", lang="fra", output_format="json", prompt_preset=None
    )


@pytest.mark.parametrize("kind", ["file_uri", "content"])
async def test_catalog_ingest_chunks_text_and_persists_for_run_owner(kind, inputs, monkeypatch):
    import contextlib

    from tldw_Server_API.app.core.Chunking import Chunker
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    path = inputs / "article.txt"
    path.write_text("a research note", encoding="utf8")
    chunk = Mock(return_value=[])
    monkeypatch.setattr(Chunker, "chunk_text_with_metadata", chunk)
    db_path = Mock(return_value=inputs / "owner.db")
    monkeypatch.setattr(DatabasePaths, "get_media_db_path", db_path)
    save = Mock(return_value=(7, None, "added"))
    db = SimpleNamespace(add_media_with_keywords=save)
    monkeypatch.setattr(ingest, "managed_media_database", lambda *a, **kw: contextlib.nullcontext(db))
    monkeypatch.setattr(ingest, "get_media_repository", lambda db: db)
    cfg = {
        kind: path.as_uri() if kind == "file_uri" else path.read_text(),
        "chunking": {"method": "words", "max_size": 80, "overlap": 2, "language": "en"},
        "indexing": {"index_in_rag": True},
        "title": "My note",
        "author": "A",
        "keywords": ["tag"],
        "overwrite": True,
    }
    r = await dispatch("media_ingest", cfg)
    assert r["text"] == "a research note" and r["media_ids"] == [7]
    db_path.assert_called_once_with(27)
    chunk.assert_called_once_with(text=r["text"], method="words", max_size=80, overlap=2, language="en")
    assert {k: save.call_args.kwargs[k] for k in ("author", "title", "keywords", "overwrite")} == {
        "author": "A",
        "title": "My note",
        "keywords": ["tag"],
        "overwrite": True,
    }


async def test_catalog_ingest_uses_legacy_url_policy_and_rejects_ambiguous_sources(inputs, monkeypatch):
    allowed = Mock(return_value=False)
    monkeypatch.setattr(ingest, "is_url_allowed_for_tenant", allowed)
    url = "https://example.org/video"
    result = await dispatch("media_ingest", {"url": url})
    allowed.assert_called_once_with(url, "default")
    assert result["metadata"][0]["status"] == "blocked_egress"
    for config in (
        {"url": url, "content": "ambiguous"},
        {"sources": [{"uri": url}], "file_uri": (inputs / "page.pdf").as_uri()},
    ):
        assert (await dispatch("media_ingest", config, catalog=False))["error"]
    assert allowed.call_count == 1


@pytest.mark.parametrize(
    "step,key,error", [("pdf_extract", "pdf_uri", "invalid_pdf_path"), ("ocr", "image_uri", "invalid_image_path")]
)
async def test_document_aliases_retain_file_containment(step, key, error, inputs, monkeypatch):
    monkeypatch.setattr(documents, "is_test_mode", lambda: False)
    for field in (key, "file_uri"):
        result = await dispatch(step, {field: (inputs.parent / "other-owner.db").as_uri()}, catalog=False)
        assert result["error"] == error


@pytest.mark.parametrize(
    "step,key,value",
    [
        ("video_concat", "transition", "crossfade"),
        ("video_concat", "transition_duration_ms", 300),
        ("subtitle_generate", "format", "ass"),
        ("pdf_extract", "page_range", "1-2"),
        ("pdf_extract", "extract_images", True),
        ("pdf_extract", "extract_tables", True),
        ("pdf_extract", "output_format", "html"),
        ("ocr", "preprocess", True),
        ("ocr", "output_format", "hocr"),
        ("media_ingest", "store_embeddings", True),
        ("media_ingest", "transcribe", True),
    ],
)
async def test_catalog_constraints_reject_unimplemented_requests(step, key, value, inputs):
    source = (inputs / "page.pdf").as_uri()
    config = {"files": [source, source]} if step == "video_concat" else {"file_uri": source}
    config[key] = value
    schema = registry.get_spec(step).config_model.model_json_schema()
    assert not jsonschema.Draft202012Validator(schema).is_valid(config)
    assert (await dispatch(step, config, catalog=False)).get("error")


async def test_ingest_owner_is_required_before_indexing(inputs):
    result = await dispatch("media_ingest", {"content": "note", "indexing": {"index_in_rag": True}}, owner=None)
    assert result["error"] == "missing_user_id"


async def test_step_types_route_publishes_adapter_catalog_fields():
    from tldw_Server_API.app.api.v1.endpoints.workflows import list_step_types

    steps = {entry["name"]: entry["schema"] for entry in await list_step_types()}
    for category, names in (("video", None), ("media", {"media_ingest", "ocr", "pdf_extract"})):
        for adapter in registry.get_catalog()[category]:
            if names is None or adapter["name"] in names:
                assert steps[adapter["name"]]["properties"] == adapter["config_schema"]["properties"]


async def test_real_stt_time_keys_are_written_to_srt(inputs, monkeypatch):
    from tldw_Server_API.app.core.Workflows.adapters.audio import stt

    monkeypatch.setattr(
        stt,
        "_speech_to_text",
        lambda *a, **kw: (
            [
                {"Time_Start": 1.5, "Time_End": 2.25, "Text": "First"},
                {"start_seconds": 3.5, "end_seconds": 4.75, "Text": "Second"},
            ],
            "en",
        ),
    )
    r = await dispatch("subtitle_generate", {"file_uri": (inputs / "second.mp4").as_uri()})
    data = Path(r["subtitle_path"]).read_text()
    assert "00:00:01,500 --> 00:00:02,250" in data
    assert "00:00:03,500 --> 00:00:04,750" in data


async def test_trim_keeps_frames_starting_between_keyframes(inputs):
    import shutil

    from tldw_Server_API.app.core.Workflows.subprocess_utils import run_checked_async

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("requires FFmpeg and ffprobe")
    source = inputs / "long-gop.mp4"
    await run_checked_async(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=32x32:r=10:d=4",
            "-c:v",
            "mpeg4",
            "-g",
            "100",
            str(source),
        ],
        timeout=30,
    )
    result = await dispatch("video_trim", {"file_uri": source.as_uri(), "start_ms": 1500, "duration_ms": 1000})
    assert result["trimmed"]
    probe = await run_checked_async(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            result["output_path"],
        ],
        timeout=30,
    )
    assert probe.stdout.strip() == b"10"


async def test_concat_rejects_unresolved_member_without_processing_subset(inputs, monkeypatch):
    spy = AsyncMock()
    monkeypatch.setattr(processing, "run_checked_async", spy)
    paths = [inputs / "second.mp4", inputs.parent / "other-owner.mp4", inputs / "source one.mkv"]
    result = await dispatch("video_concat", {"files": [path.as_uri() for path in paths]})
    assert result["error"] and not result["concatenated"]
    spy.assert_not_awaited()


async def test_media_ingest_reports_invalid_or_inapplicable_catalog_options(inputs):
    for cfg in (
        {"file_uri": ""},
        {"url": "file:///local"},
        {"file_uri": "relative"},
        {"url": "https://example.org/video", "chunking": {"method": "words"}},
        {"content": "note", "chunking": {"method": "recursive"}},
    ):
        assert (await dispatch("media_ingest", cfg, catalog=False)).get("error")


async def test_thumbnail_percent_resolves_duration_and_registers_correct_mime(inputs, monkeypatch):
    probe = SimpleNamespace(stdout=b"6.0\n")
    call = AsyncMock(side_effect=[probe, None])
    monkeypatch.setattr(processing, "run_checked_async", call)
    artifact = Mock()
    result = await registry.get_adapter("video_thumbnail")(
        {"file_uri": (inputs / "second.mp4").as_uri(), "timestamp_percent": 25, "format": "webp"},
        {"user_id": 27, "add_artifact": artifact},
    )
    assert result["generated"]
    probe_cmd, render_cmd = [entry.args[0] for entry in call.await_args_list]
    assert probe_cmd[0] == "ffprobe" and probe_cmd[-1] == str(inputs / "second.mp4")
    assert render_cmd[render_cmd.index("-ss") + 1] == "1.5"
    assert artifact.call_args.kwargs["mime_type"] == "image/webp"


async def test_catalog_ingest_persists_same_inline_text_in_each_owners_database(inputs, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_id, managed_media_database

    monkeypatch.setattr(DatabasePaths, "get_media_db_path", lambda owner: inputs / f"{owner}.db")
    for owner in (23, 72):
        r = await dispatch(
            "media_ingest",
            {"content": "Shared source text", "title": f"Owner {owner}", "indexing": {"index_in_rag": True}},
            owner=owner,
        )
        assert len(r["media_ids"]) == 1
        with managed_media_database("verify", db_path=str(inputs / f"{owner}.db")) as db:
            media = get_media_by_id(db, r["media_ids"][0])
            assert media["title"] == f"Owner {owner}"


async def test_step_types_preserves_metadata_without_loading_all_worker_categories(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.workflows import list_step_types

    monkeypatch.setattr(
        registry, "_ensure_loaded", Mock(side_effect=AssertionError("unrelated worker categories loaded"))
    )
    catalog = {entry["name"]: entry for entry in await list_step_types()}
    for name in ("video_trim", "subtitle_translate", "pdf_extract", "ocr", "media_ingest"):
        assert catalog[name]["example"] == {}
        assert catalog[name]["min_engine_version"] == catalog[name]["schema"]["min_engine_version"] == "0.1.0"
    assert catalog["branch"]["example"]["true_next"] == "step_b"


@pytest.mark.parametrize("field", ["file_uri", "sources"])
async def test_uri_escaping_respects_legacy_literal_percent_names(field, inputs):
    # Historical sources entries store a raw path after file://, including literal percent signs.
    literal = inputs / "a%20b.txt"
    decoded = inputs / "a b.txt"
    literal.write_text("literal", encoding="utf8")
    decoded.write_text("space", encoding="utf8")
    uri = decoded.as_uri()
    cfg = {"file_uri": uri} if field == "file_uri" else {"sources": [{"uri": uri}]}
    result = await dispatch("media_ingest", cfg, catalog=False)
    assert result["text"] == ("space" if field == "file_uri" else "literal")


async def test_default_chunk_method_and_explicit_no_index_are_applied(inputs, monkeypatch):
    from tldw_Server_API.app.core.Chunking import Chunker

    chunk = Mock(return_value=[])
    monkeypatch.setattr(Chunker, "chunk_text_with_metadata", chunk)
    schema = registry.get_spec("media_ingest").config_model.model_json_schema()
    assert "indexing" in schema["properties"]
    r = await dispatch(
        "media_ingest",
        {"content": "inline text", "indexing": {"index_in_rag": False}, "chunking": {"max_size": 120, "overlap": 0}},
    )
    assert not r["rag_indexed"]
    chunk.assert_called_once_with(text="inline text", method="sentences", max_size=120, overlap=0, language=None)


@pytest.mark.parametrize(
    "margin_v",
    ["10',scale=1:1,subtitles='injected", True, False, -5, "-1"],
)
async def test_subtitle_burn_rejects_invalid_or_injected_margin_v(margin_v, inputs, monkeypatch):
    spy = AsyncMock()
    monkeypatch.setattr(subtitles, "run_checked_async", spy)
    config = {
        "video_uri": (inputs / "second.mp4").as_uri(),
        "subtitle_uri": (inputs / "sub.srt").as_uri(),
        "margin_v": margin_v,
    }
    result = await dispatch("subtitle_burn", config, catalog=False)
    assert result == {"error": "invalid_margin_v", "burned": False}
    spy.assert_not_awaited()


async def test_ffmpeg_time_rejects_bool_negative_and_malformed_ms():
    from tldw_Server_API.app.core.Workflows.adapters.video._config import ffmpeg_time

    assert ffmpeg_time({"start_ms": 0}, "start") == "0"
    assert ffmpeg_time({"start_ms": 1500}, "start") == "1.5"
    for bad in (True, False, -1, "-500", "not-a-number"):
        with pytest.raises(ValueError):
            ffmpeg_time({"start_ms": bad}, "start")
    with pytest.raises(TypeError):
        ffmpeg_time({"start_ms": {"bad": 1}}, "start")


@pytest.mark.parametrize(
    "step,bad_config,expected_error,flag_key",
    [
        ("video_trim", {"start_ms": -1}, "video_trim_error", "trimmed"),
        ("video_trim", {"duration_ms": True}, "video_trim_error", "trimmed"),
        ("video_trim", {"end_ms": "not-an-int"}, "video_trim_error", "trimmed"),
        ("video_thumbnail", {"timestamp_ms": -100}, "video_thumbnail_error", "generated"),
        ("video_thumbnail", {"timestamp_ms": False}, "video_thumbnail_error", "generated"),
        ("video_thumbnail", {"timestamp_ms": "bad"}, "video_thumbnail_error", "generated"),
    ],
)
async def test_video_trim_and_thumbnail_return_error_on_invalid_ms(
    step, bad_config, expected_error, flag_key, inputs, monkeypatch
):
    spy = AsyncMock()
    monkeypatch.setattr(processing, "run_checked_async", spy)
    config = {"file_uri": (inputs / "second.mp4").as_uri(), **bad_config}
    result = await dispatch(step, config, catalog=False)
    assert result == {"error": expected_error, flag_key: False}
    spy.assert_not_awaited()


async def test_extract_frames_accepts_numeric_legacy_start_and_end(inputs, monkeypatch):
    spy = AsyncMock()
    monkeypatch.setattr(processing, "run_checked_async", spy)
    result = await dispatch(
        "video_extract_frames",
        {"input_path": "second.mp4", "start": 5, "end": 10.5},
        catalog=False,
    )
    assert "error" not in result
    cmd = spy.await_args.args[0]
    assert cmd[cmd.index("-ss") + 1] == "5"
    assert cmd[cmd.index("-to") + 1] == "10.5"
    assert all(isinstance(arg, str) for arg in cmd)
