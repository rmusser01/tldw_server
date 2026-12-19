"""Exercise ingestion's structured metrics through the cumulative registry."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from ebooklib import epub

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as audio
from tldw_Server_API.app.core.Ingestion_Media_Processing.Books import Book_Processing_Lib as books
from tldw_Server_API.app.core.Ingestion_Media_Processing.metric_labels import ingestion_labels
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext import Plaintext_Files as documents
from tldw_Server_API.app.core.Metrics import metrics_manager

pytestmark = pytest.mark.unit
_BATCH_SIZE = 12


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> metrics_manager.MetricsRegistry:
    """Allow two series to expose duplicate unlabeled events, but fewer than one per upload."""
    monkeypatch.setenv("METRICS_CUMULATIVE_SERIES_MAX_PER_METRIC", "2")
    monkeypatch.setattr(metrics_manager, "_metrics_registry", None)
    return metrics_manager.get_metrics_registry()


def _assert_batch(
    registry: metrics_manager.MetricsRegistry,
    prefix: str,
    labels: dict[str, str],
    *,
    status: bool = False,
) -> None:
    """Verify the actual cumulative series, including histograms, after the cap."""
    assert registry.get_cumulative_counter(f"{prefix}_attempt", labels) == _BATCH_SIZE
    assert registry.get_cumulative_counter(f"{prefix}_success", labels) == _BATCH_SIZE
    duration_labels = {**labels, "status": "Success"} if status else labels
    assert registry.get_metric_stats(f"{prefix}_duration", duration_labels)["count"] == _BATCH_SIZE
    assert registry.get_metric_sample_counts_by_label(f"{prefix}_duration", "file_path", missing_label="aggregate") == {
        "aggregate": _BATCH_SIZE
    }
    assert "private-source" not in registry.export_prometheus_format()


def test_pdf_metrics_keep_parser_and_status_across_uploads(registry, tmp_path: Path) -> None:
    with pdf.pymupdf.open() as doc:
        doc.new_page().insert_text((70, 70), "Test paragraph")
        payload = doc.tobytes()
    for index in range(_BATCH_SIZE):
        path = tmp_path / f"private-source-{index}.pdf"
        path.write_bytes(payload)
        result = pdf.process_pdf(path, path.name, parser="pymupdf", perform_chunking=False)
        assert result["status"] == "Success"
    _assert_batch(registry, "pdf_text_extraction", {"parser": "pymupdf"})
    _assert_batch(registry, "pdf_processing", {"parser": "pymupdf"}, status=True)


def test_pdf_errors_never_use_exception_text(registry, tmp_path: Path, monkeypatch) -> None:
    def fail(path: str) -> None:
        raise ValueError(f"sensitive diagnostic for {path}")

    monkeypatch.setattr(pdf.pymupdf4llm, "to_markdown", fail)
    for index in range(_BATCH_SIZE):
        with pytest.raises(ValueError, match="sensitive diagnostic"):
            pdf.pymupdf4llm_parse_pdf(str(tmp_path / f"private-source-{index}.pdf"))
    exported = registry.export_prometheus_format()
    assert "sensitive diagnostic" not in exported
    assert str(tmp_path) not in exported
    assert (
        registry.get_cumulative_counter("pdf_text_extraction_error", {"parser": "pymupdf4llm", "error": "ValueError"})
        == _BATCH_SIZE
    )


def test_epub_counts_one_attempt_per_upload(registry, tmp_path: Path) -> None:
    book = epub.EpubBook()
    book.set_title("Example")
    book.set_identifier("example")
    chapter = epub.EpubHtml(uid="chapter", file_name="chapter.xhtml", title="Chapter")
    chapter.content = "<h2>Chapter</h2><p>Body</p>"
    book.add_item(chapter)
    book.add_item(epub.EpubNcx())
    book.spine = [chapter]
    source = tmp_path / "sample.epub"
    epub.write_epub(str(source), book)
    payload = source.read_bytes()
    for index in range(_BATCH_SIZE):
        path = tmp_path / f"private-source-{index}.epub"
        path.write_bytes(payload)
        result = books.process_epub(str(path), perform_chunking=False)
        assert result["status"] == "Success"
    assert registry.get_cumulative_counter_total("epub_processing_attempt") == _BATCH_SIZE
    _assert_batch(registry, "epub_processing", {"extractor": "filtered"}, status=True)


def test_document_metrics_keep_status_across_uploads(registry, tmp_path: Path) -> None:
    for index in range(_BATCH_SIZE):
        path = tmp_path / f"private-source-{index}.txt"
        path.write_text("Hello", encoding="utf-8")
        result = documents.process_document_content(
            path,
            perform_chunking=False,
            chunk_options=None,
            perform_analysis=False,
            summarize_recursively=False,
            api_name=None,
            api_key=None,
            custom_prompt=None,
            system_prompt=None,
        )
        assert result["status"] == "Success"
    _assert_batch(registry, "document_processing", {}, status=True)


@pytest.mark.parametrize("convert", [documents.convert_document_to_text, documents.convert_to_plain_text])
def test_unknown_document_suffix_cannot_create_metric_names(registry, tmp_path: Path, convert) -> None:
    for index in range(_BATCH_SIZE):
        path = tmp_path / f"doc.private-source-{index}"
        with pytest.raises(ValueError, match="Unsupported"):
            convert(path)
    assert "private" not in registry.export_prometheus_format()
    assert registry.get_cumulative_counter("other_conversion_error", {"error": "ValueError"}) == _BATCH_SIZE


@pytest.mark.parametrize("model", ["large-v3", "other"])
def test_transcription_preserves_known_models_without_paths_or_segment_counts(
    registry,
    tmp_path: Path,
    monkeypatch,
    model: str,
) -> None:
    class Model:
        def transcribe(self, path: str, **_kwargs):
            segment = SimpleNamespace(start=0, end=1, text="Hello")
            return [segment] * int(Path(path).stem.split("-")[-1]), None

    monkeypatch.setattr(audio, "get_whisper_model", lambda *_args, **_kwargs: Model())
    for index in range(1, _BATCH_SIZE + 1):
        path = tmp_path / f"private-source-{index}.wav"
        path.touch()
        requested = model if model != "other" else str(tmp_path / f"private-model-{index}")
        assert len(audio.speech_to_text(path, requested, persist_segments=False)) == index
    _assert_batch(registry, "speech_to_text", {"model": model})
    assert "private-model" not in registry.export_prometheus_format()


def test_wav_conversion_counts_across_files_and_redacts_errors(registry, tmp_path: Path, monkeypatch) -> None:
    attempts = set()

    def run(command, **_kwargs):
        if command[-1].endswith("-0.wav") and command[-1] not in attempts:
            attempts.add(command[-1])
            return SimpleNamespace(returncode=1, stderr="retry")

        if command[-1].endswith("bad.wav"):
            raise PermissionError(f"sensitive diagnostic for {command[-1]}")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(audio, "SKIP_AUDIO_PREVALIDATION", True)
    monkeypatch.setattr(audio, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(audio.subprocess, "run", run)
    monkeypatch.setattr(audio, "_FFMPEG_VERSION_CHECKED", False)
    monkeypatch.setattr(audio, "_FFMPEG_CMD_FOR_VERSION", None)
    for index in range(_BATCH_SIZE):
        path = tmp_path / f"private-source-{index}.mp3"
        path.touch()
        assert audio.convert_to_wav(str(path)) == str(path.with_suffix(".wav"))
    _assert_batch(registry, "convert_to_wav", {})
    for index in range(_BATCH_SIZE):
        path = tmp_path / f"private-source-{index}-bad.mp3"
        path.touch()
        with pytest.raises(audio.ConversionError, match="sensitive diagnostic"):
            audio.convert_to_wav(str(path))
    assert registry.get_cumulative_counter("convert_to_wav_error", {"error": "PermissionError"}) == _BATCH_SIZE
    assert "sensitive diagnostic" not in registry.export_prometheus_format()


@pytest.mark.parametrize(("requested", "expected"), [("OpenAI", "openai"), ("private-source", "other")])
def test_analysis_metric_bounds_provider_without_changing_requests(
    registry,
    tmp_path: Path,
    monkeypatch,
    requested: str,
    expected: str,
) -> None:
    path = tmp_path / "private-source.txt"
    path.write_text("Example document", encoding="utf-8")
    calls = []

    def analyze(api_name, *_args, **_kwargs):
        calls.append(api_name)
        return "Analysis"

    monkeypatch.setattr(documents, "analyze", analyze)
    documents.process_document_content(
        path,
        perform_chunking=False,
        chunk_options=None,
        perform_analysis=True,
        summarize_recursively=False,
        api_name=requested,
        api_key=None,
        custom_prompt=None,
        system_prompt=None,
    )
    assert calls == [requested]
    assert registry.get_cumulative_counter("document_analysis_attempt", {"api_name": expected}) == 1


def test_unknown_markup_format_and_error_counter_are_bounded(registry, tmp_path: Path) -> None:
    for index in range(_BATCH_SIZE):
        result = books._process_markup_or_plain_text(
            str(tmp_path / "private-source"),
            f"private-format-{index}",
        )
        assert result["status"] == "Error"
    assert registry.get_cumulative_counter("other_processing_error", {"error": "ValueError"}) == _BATCH_SIZE
    assert registry.get_cumulative_counter_total("other_processing_error") == _BATCH_SIZE
    assert "private" not in registry.export_prometheus_format()


def test_only_known_dimensions_and_categories_reach_ingestion_labels() -> None:
    class PrivateFailure(Exception):
        pass

    assert ingestion_labels(
        parser="docling+ocr",
        error=PrivateFailure("private-source"),
        file_path="private-source",
        model="private-model",
        api_name="private-api",
        extractor="private-reader",
        status="private-status",
    ) == {
        "parser": "docling+ocr",
        "error": "other",
        "model": "other",
        "api_name": "other",
        "extractor": "other",
        "status": "other",
    }


def test_audio_failures_keep_one_category_per_request(registry, tmp_path: Path, monkeypatch) -> None:
    class EmptyModel:
        def transcribe(self, *_args, **_kwargs):
            return [], None

    monkeypatch.setattr(audio, "get_whisper_model", lambda *_args, **_kwargs: EmptyModel())
    for index in range(_BATCH_SIZE):
        path = tmp_path / f"private-source-{index}.wav"
        path.touch()
        with pytest.raises(RuntimeError, match="Error during transcription"):
            audio.speech_to_text(path, "whisper-large-v3-turbo", persist_segments=False)
    assert registry.get_cumulative_counter_total("speech_to_text_error") == _BATCH_SIZE
    assert (
        registry.get_cumulative_counter(
            "speech_to_text_error",
            {
                "model": "large-v3-turbo",
                "error": "No transcription produced",
            },
        )
        == _BATCH_SIZE
    )
    assert "private-source" not in registry.export_prometheus_format()


def test_missing_audio_path_never_reaches_metrics(registry, tmp_path: Path) -> None:
    for index in range(_BATCH_SIZE):
        with pytest.raises(FileNotFoundError):
            audio.speech_to_text(tmp_path / f"private-source-{index}.wav")
    assert registry.get_cumulative_counter("speech_to_text_error", {"error": "Audio file not found"}) == _BATCH_SIZE
    assert "private-source" not in registry.export_prometheus_format()
