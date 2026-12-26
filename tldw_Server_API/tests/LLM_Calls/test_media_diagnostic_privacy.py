"""Content and credentials belong to provider inputs and results, never diagnostics."""

import json

import pymupdf
import pytest
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summary
from tldw_Server_API.app.core.Utils import Utils

pytestmark = pytest.mark.unit


@pytest.fixture
def messages():
    captured = []
    sink = logger.add(captured.append, level="TRACE", serialize=True)
    try:
        yield captured
    finally:
        logger.remove(sink)


@pytest.mark.asyncio
async def test_signed_image_url_is_not_a_diagnostic(messages):
    url = "https://private-user:private-password@images.example.org/private-path?signature=private-token#private-anchor"
    text, images = await chat._process_content_for_db_sync(
        [{"type": "image_url", "image_url": {"url": url}}], "conv-42"
    )
    assert text == [f"<Image URL (not processed): {url}>"]
    assert not images
    output = "".join(messages)
    assert "conv-42" in output and "image_url" in output
    assert "private-" not in output


@pytest.mark.parametrize("credential", [None, "private-credential"])
def test_analysis_and_pdf_log_sizes_without_copying_payloads(messages, monkeypatch, tmp_path, credential):
    calls = []

    def adapter(**kwargs):
        calls.append((kwargs["text_to_summarize"], kwargs["api_key"]))
        return "private-result"

    monkeypatch.setattr(summary, "_summarize_via_adapter", adapter)
    result = summary.analyze("openai", [{"Text": "private-transcript"}], "private-prompt", api_key=credential)
    assert result == "private-result"
    path = tmp_path / "report.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((30, 30), "private-document")
        doc.save(path)
    processed = pdf.process_pdf(
        path,
        path.name,
        parser="pymupdf",
        perform_chunking=False,
        perform_analysis=True,
        api_name="openai",
        api_key=credential,
        custom_prompt="private-prompt",
    )
    assert processed["analysis"] == "private-result"
    assert [key for _, key in calls] == [credential, credential]
    assert "private-transcript" in calls[0][0] and "private-document" in calls[1][0]
    output = "".join(messages)
    assert "length" in output.lower()
    assert "private-" not in output


def test_segment_diagnostics_do_not_format_payloads(messages):
    class Segment(dict):
        def __repr__(self):
            raise AssertionError("segment rendered for logging")

    normal = [Segment(Text="private-source")]
    unsupported = [Segment(unknown="private-unsupported")]
    assert summary.extract_text_from_segments(normal) == "private-source"
    assert json.loads(summary.extract_text_from_segments(unsupported)) == unsupported
    assert Utils.extract_text_from_segments(normal) == "private-source"
    assert Utils.extract_text_from_segments(unsupported) == "Error: Unable to extract transcription"
    output = "".join(messages)
    assert "list length=1" in output
    assert "private-" not in output


@pytest.mark.asyncio
async def test_persistence_service_redacts_all_raw_error_branches(messages, monkeypatch):
    from tldw_Server_API.app.core.Chat import persistence_service

    class _BadPartModel:
        def model_dump(self, **_kw):
            raise ValueError("private-part-dump-secret")

        def __str__(self):
            return "fallback-part"

    class _BadImageUrlObj:
        url = "https://private-url-secret.example/img.png"

        def model_dump(self, **_kw):
            raise RuntimeError("private-image-obj-secret")

    class _ImagePartAttr:
        type = "image_url"
        image_url = _BadImageUrlObj()

    class _FailingChunkedProcessor:
        async def process_image_url(self, _url, _max_bytes):
            return False, None, None, "private-chunked-error-secret"

    monkeypatch.setattr(
        persistence_service._chunked_image_processor,
        "get_image_processor",
        lambda: _FailingChunkedProcessor(),
    )

    large_data_url = "data:image/png;base64," + ("A" * 100020)
    text, images = await chat._process_content_for_db_sync(
        [
            _BadPartModel(),
            _ImagePartAttr(),
            {"type": "image_url", "image_url": {"url": large_data_url}},
        ],
        "conv-redaction",
    )
    assert images == []
    assert any("fallback-part" in t for t in text)
    assert any("private-chunked-error-secret" in t for t in text)
    output = "".join(messages)
    assert "conv-redaction" in output
    assert "model_dump failed for part type=_BadPartModel" in output
    assert "model_dump failed for image_url_obj" in output
    assert "Large image processing failed for conv=conv-redaction" in output
    assert "private-" not in output
