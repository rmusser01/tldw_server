"""Exercise optional media analysis at the provider boundary without contacting a model."""

from __future__ import annotations

import wave
from types import SimpleNamespace

import pymupdf
import pytest

from tldw_Server_API.app.core import Chunking
from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Files as audio
from tldw_Server_API.app.core.Ingestion_Media_Processing.Books import Book_Processing_Lib as books
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext import Plaintext_Files as docs
from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import Video_DL_Ingestion_Lib as video
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summary
from tldw_Server_API.tests.MediaIngestion_NEW.unit.test_epub_reading_order import write_book

ANSWER = "Error: the sensor reported a fault on Monday."
SOURCE = "Project Cedar source."
PROCESSORS = ("pdf", "epub", "document", "markup", "video")


def _provider(monkeypatch, answers, *, missing_model=False):
    requests = []
    responses = iter(answers)

    def chat(request, timeout=None):
        requests.append(request["messages"][0]["content"])
        answer = next(responses, None)
        if answer is None:
            raise RuntimeError("private-provider-detail")
        return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}

    adapter = SimpleNamespace(chat=chat)
    monkeypatch.setattr(summary, "get_registry", lambda: SimpleNamespace(get_adapter=lambda _: adapter))
    monkeypatch.setattr(summary, "load_and_log_configs", lambda: {})
    monkeypatch.setattr(summary, "resolve_provider_model", lambda *_: None if missing_model else "model")
    monkeypatch.setattr(summary, "resolve_provider_api_key_from_config", lambda *_: None)
    return requests


def _run_video(tmp_path, monkeypatch, options):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(video, "perform_transcription", lambda **_: (None, [{"Text": SOURCE, "start": 0, "end": 1}]))
    return video.process_single_video(
        str(path),
        start_seconds=0,
        end_seconds=None,
        diarize=False,
        vad_use=False,
        transcription_model="base",
        transcription_language="en",
        custom_prompt=None,
        system_prompt=None,
        chunk_method="words",
        max_chunk_size=40,
        chunk_overlap=0,
        use_adaptive_chunking=False,
        use_multi_level_chunking=False,
        chunk_language="en",
        use_cookies=False,
        cookies=None,
        timestamp_option=False,
        temp_dir=str(tmp_path),
        **options,
    )


def _run_audio(tmp_path, monkeypatch, options):
    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\0\0" * 800)
    monkeypatch.setattr(audio, "speech_to_text", lambda **_: [{"Text": SOURCE, "start_seconds": 0, "end_seconds": 1}])
    monkeypatch.setattr(audio, "check_transcription_model_status", lambda _: {"available": True, "usable": True})
    return audio.process_audio_files(inputs=[str(path)], transcription_model="base", **options)["results"][0]


def _run_processor(kind, tmp_path, monkeypatch, count=0):
    options = {
        "perform_chunking": bool(count),
        "perform_analysis": True,
        "api_name": "llama",
        "summarize_recursively": bool(count),
    }

    def chunks(*args, **kwargs):
        return [{"text": f"passage {n}", "metadata": {"index": n}} for n in range(count)]

    for module in (Chunking, books, docs, video):
        monkeypatch.setattr(module, "improved_chunking_process", chunks)
    if kind == "pdf":
        path = tmp_path / "source.pdf"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((30, 30), SOURCE)
            doc.save(path)
        monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda *_args, **_kwargs: SOURCE)
        return pdf.process_pdf(str(path), path.name, **options)
    if kind == "epub":
        path = write_book(tmp_path / "source.epub", ["first", "second"])
        return books.process_epub(str(path), **options)
    if kind == "video":
        return _run_video(tmp_path, monkeypatch, options)
    if kind == "audio":
        return _run_audio(tmp_path, monkeypatch, options)
    if kind == "reuse":
        text, warnings, blocks = persistence._synthesize_reused_transcript_analysis_sync(
            process_result={"content": SOURCE},
            form_data=SimpleNamespace(**options),
            chunk_options={"method": "words"},
        )
        return {"analysis": text, "warnings": warnings, "chunks": blocks}
    path = tmp_path / "source.txt"
    path.write_text(SOURCE)
    if kind == "document":
        return docs.process_document_content(
            path, chunk_options=None, api_key=None, custom_prompt=None, system_prompt=None, **options
        )
    return books._process_markup_or_plain_text(str(path), "text", **options)


@pytest.mark.parametrize("kind", [*PROCESSORS, "audio"])
@pytest.mark.parametrize("outcome", ["raised", "missing_model", "success"])
def test_media_retains_only_real_provider_text(tmp_path, monkeypatch, kind, outcome):
    success = outcome == "success"
    calls = _provider(monkeypatch, [ANSWER] if success else [], missing_model=outcome == "missing_model")
    item = _run_processor(kind, tmp_path, monkeypatch)
    assert item["content"]
    assert len(calls) == (0 if outcome == "missing_model" else 1)
    assert item["analysis"] == (ANSWER if success else None)
    if not success:
        assert item["warnings"]
        assert item["status"] == "Warning"
        assert "private-provider-detail" not in str(item)
    for chunk in item.get("chunks") or []:
        key = "summary" if kind == "markup" else "analysis"
        assert chunk["metadata"].get(key) == (ANSWER if success else None)


@pytest.mark.parametrize("kind", [*PROCESSORS, "reuse"])
@pytest.mark.parametrize("outcome", ["no_success", "mixed", "failed_synthesis"])
def test_recursive_pass_uses_only_successful_text(tmp_path, monkeypatch, kind, outcome):
    answers = {
        "no_success": [None, None],
        "mixed": [ANSWER, None, "second result", "final result"],
        "failed_synthesis": [ANSWER, "second result", None],
    }[outcome]
    calls = _provider(monkeypatch, answers)
    count = 3 if outcome == "mixed" else 2
    result = _run_processor(kind, tmp_path, monkeypatch, count=count)
    assert result["warnings"]
    assert len(calls) == len(answers)
    assert calls[:count] == [f"passage {i}" for i in range(count)]
    expected_chunks = answers[:count]
    key = "summary" if kind in {"markup", "reuse", "video"} else "analysis"
    assert [chunk["metadata"].get(key) for chunk in result["chunks"]] == expected_chunks
    if outcome == "no_success":
        assert result["analysis"] is None
    else:
        combined = ANSWER + "\n\n---\n\nsecond result"
        assert calls[-1].startswith(combined)
        assert "Provider request failed" not in calls[-1]
        assert result["analysis"] == ("final result" if outcome == "mixed" else combined)
    assert "private-provider-detail" not in str(result)


@pytest.mark.parametrize("strategy", ["recursive_summarization", "chunked_summarization"])
def test_typed_audio_chunk_modes_preserve_successful_error_prefix(monkeypatch, strategy):
    calls = _provider(monkeypatch, [ANSWER, "last"])
    monkeypatch.setattr(summary, "improved_chunking_process", lambda *_: [{"text": "alpha"}, {"text": "beta"}])
    result = summary.analyze("llama", "text", None, raise_on_error=True, **{strategy: True})
    if strategy == "recursive_summarization":
        assert result == "last"
        assert calls == ["alpha", ANSWER + "\n\n---\n\nbeta"]
    else:
        assert result == ANSWER + "\n\n---\n\nlast"


@pytest.mark.parametrize("strategy", ["recursive_summarization", "chunked_summarization"])
def test_typed_chunking_failure_never_becomes_a_summary(monkeypatch, strategy):
    monkeypatch.setattr(summary, "improved_chunking_process", lambda *_: [])
    with pytest.raises(summary.SummaryProviderError):
        summary.analyze("llama", "text", None, raise_on_error=True, **{strategy: True})
    assert summary.analyze("llama", "text", None, **{strategy: True}).startswith("Error:")
