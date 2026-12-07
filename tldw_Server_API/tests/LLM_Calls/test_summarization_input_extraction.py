"""Input extraction for ``analyze()`` (TASK-13288, supersedes the TASK-2425 note).

``Summarization_General_Lib`` used to define ``extract_text_from_input`` twice. The
first copy read any string that named an existing file; the second, which won at
runtime, did not. That shadowing was the only thing keeping a caller-controlled
path from being read through ``analyze()``. These tests pin the security property
directly and cover the input shapes the surviving copy used to drop.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as sgl


@pytest.fixture
def dispatched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture the text analyze() hands to the provider."""
    seen: list[str] = []

    def chat(request: dict, *, timeout=None) -> dict:
        seen.append(request["messages"][0]["content"])
        return {"choices": [{"message": {"content": "summary"}}]}

    registry = {"openai": SimpleNamespace(chat=chat)}
    monkeypatch.setattr(sgl, "get_registry", lambda: SimpleNamespace(get_adapter=registry.get))
    monkeypatch.setattr(sgl, "load_and_log_configs", lambda: {"openai_api": {"model": "summary-test"}})
    return seen


def test_single_module_level_definition() -> None:
    source = open(sgl.__file__, encoding="utf-8").read()
    assert source.count("\ndef extract_text_from_input(") == 1
    assert "F811" not in source


@pytest.mark.parametrize("key", ["text", "content"])
def test_dict_text_and_content_keys_reach_the_provider(dispatched: list[str], key: str) -> None:
    result = sgl.analyze("openai", {key: "the body"}, None)

    assert result == "summary", result
    assert dispatched == ["the body"]


def test_filesystem_path_is_not_read(dispatched: list[str], tmp_path: Any) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-FILE-CONTENTS", encoding="utf-8")

    sgl.analyze("openai", str(secret), None)

    assert dispatched == [str(secret)], "the path must be treated as literal text"
    assert "TOP-SECRET-FILE-CONTENTS" not in "".join(dispatched)


def test_extractor_never_opens_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    secret = tmp_path / "secret.json"
    secret.write_text('{"text": "leaked"}', encoding="utf-8")

    def _no_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("extract_text_from_input must not open files")

    monkeypatch.setattr("builtins.open", _no_open)
    assert sgl.extract_text_from_input(str(secret)) == str(secret)


@pytest.mark.parametrize("raw", ["123", "true", "null", '"quoted"', "[1, 2]"])
def test_scalar_or_non_object_json_is_literal_text(dispatched: list[str], raw: str) -> None:
    result = sgl.analyze("openai", raw, None)

    assert result == "summary", result
    assert dispatched == [raw]


def test_known_media_fields_are_still_labelled() -> None:
    text = sgl.extract_text_from_input(
        {"title": "T", "description": "D", "transcription": [{"Text": "a"}, {"Text": "b"}]}
    )
    assert text == "Title: T\n\nDescription: D\n\nTranscription: a b"

_SEGMENTS = [{"start": 0, "text": "First."}, {"start": 1, "Text": "Second."}]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("  ordinary article\n", "  ordinary article\n"),
        ('{"content": "Body"}', "Body"),
        ('  { "figures": [1, false], "path": "\\u0061" }\n', '  { "figures": [1, false], "path": "\\u0061" }\n'),
        (_SEGMENTS, "First. Second."),
        ({"segments": _SEGMENTS}, "Segments: First. Second."),
        (
            json.dumps({"title": "T", "description": "D", "transcription": _SEGMENTS}),
            "Title: T\n\nDescription: D\n\nTranscription: First. Second.",
        ),
        ({"transcription": "continuous text"}, "Transcription: continuous text"),
        (json.dumps(_SEGMENTS), json.dumps(_SEGMENTS)),  # An encoded JSON array is literal source.
    ],
    ids=[
        "text",
        "encoded-content",
        "json-source",
        "segment-list",
        "segments",
        "transcription",
        "transcript-string",
        "json-array",
    ],
)
def test_document_and_transcript_text_reaches_adapter(dispatched, source, expected):
    assert sgl.analyze("openai", source, None) == "summary"
    assert dispatched == [expected]


@pytest.mark.parametrize("source", [{"counts": [3, False, None]}, [{"text": "ordinary data"}, {"count": 2}]])
def test_unstructured_native_json_reaches_adapter_without_python_repr(dispatched, source):
    assert sgl.analyze("openai", source, None) == "summary"
    assert len(dispatched) == 1
    assert json.loads(dispatched[0]) == source


def test_literal_json_beyond_decoder_limits_is_still_document_text(dispatched):
    raw = '{"values":' + "[" * 2000 + "0" + "]" * 2000 + "}"
    assert sgl.analyze("openai", raw, None) == "summary"
    assert dispatched == [raw]


@pytest.mark.parametrize("kind", ["path", "json-document"])
def test_reading_route_summarizes_the_saved_literal_text(dispatched, monkeypatch, tmp_path, kind):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import reading
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    path = tmp_path / "article.json"
    path.write_text('{"content":"private file contents"}', encoding="utf-8")
    text = str(path) if kind == "path" else '{"description":"manifest", "dependencies":{"lib":2}}'
    api = FastAPI()
    api.include_router(reading.router, prefix="/api/v1")
    api.dependency_overrides[get_request_user] = lambda: User(id=17, username="reader", is_active=True)
    with TestClient(api) as client:
        saved = client.post("/api/v1/reading/save", json={"url": "https://example.test/text", "content": text})
        assert saved.status_code == 200, saved.text
        reply = client.post(f"/api/v1/reading/items/{saved.json()['id']}/summarize", json={"provider": "openai"})
    assert reply.status_code == 200, reply.text
    assert reply.json()["summary"] == "summary"
    assert dispatched == [text]

@pytest.mark.parametrize("kind", ["json", "pdf"])
def test_ingestion_summarizes_the_json_document_content_as_converted(dispatched, tmp_path, kind):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext.Plaintext_Files import process_document_content

    source = '{"description":"manifest", "dependencies":{"lib":2}}'
    if kind == "pdf":
        import pymupdf

        from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import process_pdf

        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), source)
            data = document.tobytes()
        result = process_pdf(
            data,
            "manifest.pdf",
            parser="pymupdf",
            perform_chunking=True,
            chunk_options={"method": "paragraphs", "max_size": 1, "overlap": 0},
            perform_analysis=True,
            api_name="openai",
        )
    else:
        path = tmp_path / "manifest.json"
        path.write_text(source, encoding="utf-8")
        result = process_document_content(path, False, None, True, False, "openai", None, None, None)

    chunks = [chunk["text"] for chunk in result["chunks"]]
    assert any(chunk.lstrip().startswith("{") and json.loads(chunk) == json.loads(source) for chunk in chunks)
    assert dispatched == chunks
