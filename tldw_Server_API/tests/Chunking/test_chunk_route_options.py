"""Exercise the public chunking routes with the actual strategy implementations."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from tldw_Server_API.app.api.v1.endpoints import chunking
from tldw_Server_API.app.core.Provider_Credentials import byok_helpers

pytestmark = pytest.mark.integration


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(chunking.chunking_router)
    app.dependency_overrides[chunking.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[chunking.try_get_media_db_for_user] = lambda: None
    with TestClient(app) as session:
        yield session


@pytest.fixture(params=["text", "file"])
def submit(request, client):
    def send(source, options, filename="input.txt"):
        if request.param == "text":
            response = client.post(
                "/chunk_text",
                json={"text_content": source, "options": options, "file_name": filename},
            )
        else:
            response = client.post("/chunk_file", files={"file": (filename, source.encode())}, data=options)
        assert response.status_code == 200, response.text
        return response.json()

    return send


def test_multilevel_preserves_repeated_paragraph_positions(submit):
    source = "alpha one\n\nalpha one"
    result = submit(source, {"max_size": 20, "overlap": 0, "multi_level": True})
    assert result["applied_options"]["multi_level"] is True
    assert [row["text"] for row in result["chunks"]] == ["alpha one", "alpha one"]
    for index, row in enumerate(result["chunks"]):
        meta = row["metadata"]
        assert meta["index"] == meta["paragraph_index"] == index
        assert meta["start_index"] == index * 11
        assert source[meta["start_index"] : meta["end_index"]] == row["text"]
        assert meta["word_count"] == 2 and meta["chunk_method"] == "words"


@pytest.mark.parametrize("key", ["__tldw_frontmatter__", "_info"])
def test_frontmatter_preserves_body_offsets_and_metadata(submit, key):
    prefix = '\t{"' + key + '":true,"topic":"alpha one"}\r\n'
    source = prefix + "alpha one   beta two"
    options = {"max_size": 2, "overlap": 0}
    if key != "__tldw_frontmatter__":
        options["frontmatter_sentinel_key"] = key
    result = submit(source, options)
    first, second = result["chunks"]
    assert first["text"] == "alpha one"
    assert first["metadata"]["start_index"] == len(prefix)
    assert first["metadata"]["initial_document_json_metadata"] == {"topic": "alpha one"}
    assert "initial_document_json_metadata" not in second["metadata"]
    assert second["text"] == "beta two"
    assert second["metadata"]["end_index"] == len(source)
    assert result["applied_options"]["frontmatter_sentinel_key"] == key


def test_empty_frontmatter_key_reports_the_default_used_for_parsing(submit):
    prefix = '{"__tldw_frontmatter__":true}\n'
    result = submit(prefix + "body", {"frontmatter_sentinel_key": ""})
    (chunk,) = result["chunks"]
    assert chunk["text"] == "body"
    assert chunk["metadata"]["start_index"] == len(prefix)
    assert result["applied_options"]["frontmatter_sentinel_key"] == "__tldw_frontmatter__"


def test_frontmatter_opt_out_and_default_metadata(submit):
    source = '{"__tldw_frontmatter__":true}\nalpha   one'
    result = submit(source, {"enable_frontmatter_parsing": False})
    assert result["applied_options"]["enable_frontmatter_parsing"] is False
    assert result["chunks"] == [
        {
            "text": source,
            "metadata": {
                "index": 0,
                "start_index": 0,
                "end_index": len(source),
                "word_count": 3,
                "language": "en",
                "chunk_method": "words",
                "max_size": 400,
                "overlap": 200,
            },
        }
    ]


def test_adaptive_reports_effective_size_and_changes_real_windows(submit):
    source = "word " * 2000
    options = {"max_size": 100, "overlap": 0}
    static = submit(source, options)
    result = submit(source, {**options, "adaptive": True})
    assert len(static["chunks"][0]["text"].split()) == 100
    assert result["applied_options"]["max_size"] == 120
    first = result["chunks"][0]
    assert first["metadata"]["max_size"] == len(first["text"].split()) == 120
    assert first["metadata"]["end_index"] == len(first["text"])
    assert first["metadata"]["adaptive_chunking_used"] is True


@pytest.mark.parametrize("language", [None, "javascript"])
def test_code_filename_hint_respects_explicit_language(submit, language):
    options = {"method": "code", "code_mode": "AUTO", "max_size": 32, "overlap": 0}
    if language:
        options["language"] = language
    function = "@wrap\ndef hello():\n    return 1\n"
    source = "value=1\n" + function + "\nprint(hello())\n"
    result = submit(source, options, "example.PY")
    texts = [item["text"] for item in result["chunks"]]
    assert "".join(texts) == source
    assert (function in texts) is (language is None)
    assert result["applied_options"]["language"] == (language or "python")
    assert result["applied_options"]["code_mode"] == "auto"
    meta = result["chunks"][0]["metadata"]
    assert meta["language"] == (language or "python")
    assert meta["code_mode_used"] == "auto"


def test_code_filename_hint_keeps_default_mode_with_frontmatter(submit):
    options = {"method": "code", "max_size": 32, "overlap": 0}
    prefix = '{"__tldw_frontmatter__":true}\n'
    source = "value=1\n@wrap\ndef hello():\n    return 1\n\nprint(hello())\n"
    plain = submit(source, options, "example.py")
    parsed = submit(prefix + source, options, "example.py")
    assert parsed["applied_options"] == plain["applied_options"]
    assert parsed["applied_options"]["code_mode"] is None
    texts = [row["text"] for row in parsed["chunks"]]
    assert "".join(texts) == source
    assert texts == [row["text"] for row in plain["chunks"]]
    assert plain["chunks"][0]["metadata"]["code_mode_used"] == "auto"
    for row in parsed["chunks"]:
        meta = row["metadata"]
        assert meta["code_mode_used"] == "auto"
        assert (prefix + source)[meta["start_index"] : meta["end_index"]] == row["text"]


@pytest.mark.parametrize(
    "fields",
    [
        {"max_size": 0},
        {"overlap": -1},
        {"max_size": 4, "overlap": 4},
        {"method": "WORDS", "max_size": 1, "overlap": 1},
        {"code_mode": "invalid"},
        {"semantic_similarity_threshold": 1.1},
        {"semantic_overlap_sentences": -1},
        {"method": "rolling_summarize", "summarization_detail": 1.1},
        {"method": "rolling_summarize", "llm_step_temperature": 2.1},
        {"method": "rolling_summarize", "llm_step_max_tokens": 0},
    ],
)
def test_invalid_form_options_before_upload_read_or_provider_setup(client, monkeypatch, fields):
    work = []

    async def unexpected_read(*args, **kwargs):
        work.append("read")
        raise AssertionError("file read before validation")

    monkeypatch.setattr(UploadFile, "read", unexpected_read)
    monkeypatch.setattr(byok_helpers, "load_server_config_snapshot", lambda: work.append("provider setup"))
    response = client.post("/chunk_file", files={"file": ("sample.txt", b"body")}, data=fields)
    assert work == []
    assert response.status_code == 422
    detail = response.json()["detail"]
    if "llm_step_max_tokens" in fields:
        assert [(error["loc"], error["type"]) for error in detail] == [
            (["body", "llm_step_max_tokens"], "greater_than")
        ]
    else:
        assert detail == "Invalid chunking options."


def test_flattened_suggestions_match_json_and_null_defaults(client):
    text = "a b c d"
    form = client.post(
        "/chunk_file",
        files={"file": ("same.txt", text.encode())},
        data={
            "llm_step_temperature": 0,
            "llm_step_system_prompt": "one line",
            "llm_step_max_tokens": 4,
        },
    )
    body = client.post(
        "/chunk_text",
        json={
            "text_content": text,
            "file_name": "same.txt",
            "options": {
                "language": None,
                "max_size": None,
                "overlap": None,
                "llm_options_for_internal_steps": {
                    "temperature": 0,
                    "system_prompt_for_step": "one line",
                    "max_tokens_per_step": 4,
                },
            },
        },
    )
    assert form.status_code == body.status_code == 200
    assert form.json() == body.json()
    applied = form.json()["applied_options"]
    assert applied["llm_options_for_internal_steps"]["temperature"] == 0
    assert applied["max_size"] == 400 and applied["overlap"] == 200


def test_frontmatter_and_header_offsets_with_multilevel(submit):
    header = "This text was transcribed using a model.\n\n"
    prefix = '{"__tldw_frontmatter__":true,"author":"a"}\n' + header
    source = prefix + "alpha one\n\nbeta two"
    first, second = submit(source, {"multi_level": True})["chunks"]
    assert first["metadata"]["initial_document_header_text"] == header
    assert first["metadata"]["start_index"] == len(prefix)
    assert second["metadata"]["start_index"] == source.index("beta")
    assert second["text"] == "beta two"


def test_non_applicable_modes_reported_inactive_and_xml_remains_decoded(submit):
    prefix = '{"__tldw_frontmatter__":true}\n'
    result = submit(
        prefix + "<p>A&amp;B</p>",
        {"method": "xml", "multi_level": True, "adaptive": True, "overlap": 0},
    )
    assert result["applied_options"]["adaptive"] is False
    assert result["applied_options"]["multi_level"] is False
    (row,) = result["chunks"]
    assert row["text"] == "A&B"
    assert row["metadata"]["start_index"] == len(prefix) + 3
    assert row["metadata"]["end_index"] == len(prefix) + 10


def test_frontmatter_retains_proposition_provenance(submit):
    source = '{"__tldw_frontmatter__":true}\nClouds   gather.'
    (chunk,) = submit(source, {"method": "propositions", "max_size": 1, "overlap": 0})["chunks"]
    metadata = chunk["metadata"]
    assert metadata["engine"] == "heuristic"
    assert source[metadata["start_index"] : metadata["end_index"]] == chunk["text"] == "Clouds   gather."
    assert "min_proposition_length" not in metadata
