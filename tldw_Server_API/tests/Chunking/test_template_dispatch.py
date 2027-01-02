"""Exercise persisted chunking templates through both API entry points."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import chunking, chunking_templates
from tldw_Server_API.app.core import Chunking
from tldw_Server_API.app.core.Chunking.strategies.json_xml import JSONChunkingStrategy
from tldw_Server_API.app.core.Chunking.templates import TemplateProcessor
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib
from tldw_Server_API.app.core.Provider_Credentials import byok_helpers, provider_credential_runtime

APPLY = "/chunking/templates/apply"
TEXT = "one two three four five six seven"
NAME = "dispatch-example"


@pytest.fixture
def catalog(tmp_path):
    """Mount the real routes with an owner-scoped SQLite template catalog."""
    db = MediaDatabase(db_path=str(tmp_path / "catalog.db"), client_id="dispatch")
    app = FastAPI()
    app.include_router(chunking_templates.router)
    app.include_router(chunking.chunking_router)
    app.dependency_overrides[chunking.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[chunking_templates.get_media_db_for_user] = lambda: db
    app.dependency_overrides[chunking.try_get_media_db_for_user] = lambda: db

    def save(**definition):
        db.create_chunking_template(name=NAME, template_json=json.dumps(definition), user_id="1")

    try:
        with TestClient(app) as client:
            yield client, save
    finally:
        db.close_connection()


@pytest.fixture
def no_fallback(monkeypatch):
    """Only absent templates may use the ordinary processing path."""
    fallback = Mock(side_effect=AssertionError("unexpected ordinary chunking pass"))
    monkeypatch.setattr(Chunking, "improved_chunking_process", fallback)
    yield
    fallback.assert_not_called()


@pytest.mark.parametrize("field", ["config", "params"])
def test_apply_overrides_stage_even_when_hierarchy_has_boundaries(catalog, field):
    client, save = catalog
    saved = {
        "overlap": 1,
        "hierarchical": True,
        "hierarchical_template": {"boundaries": []},
        "min_chunk_size": 0,
        "private_option": "hidden",
    }
    save(chunking={"method": "words", "max_size": 5, field: saved})
    options = {"max_size": 3, "overlap": 0, "hierarchical": False, "min_chunk_size": 2}
    body = {"template_name": NAME, "text": TEXT, "override_options": options}
    response = client.post(APPLY + "?include_metadata=true", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert [row["text"] for row in data["chunks"]] == ["one two three", "four five six seven"]
    assert all("ancestry_titles" not in row["metadata"] for row in data["chunks"])
    applied = data["metadata"]["applied_options"]
    assert applied.items() >= options.items()
    assert "hidden" not in response.text


@pytest.mark.parametrize("merge", [False, True])
def test_postprocessing_preserves_hierarchy_and_reports_ambiguous_ranges(catalog, merge):
    client, save = catalog
    post = [{"operation": "filter_empty", "config": {"min_length": 2}}]
    if merge:
        post.append({"type": "merge_small", "params": {"min_size": 1000, "separator": "|"}})
    save(
        preprocessing=[{"type": "detect_language"}],
        chunking={"method": "words", "config": {"max_size": 2, "overlap": 0, "hierarchical": True}},
        postprocessing=post,
    )
    body = {"template_name": NAME, "text": "alpha beta gamma delta x"}
    rich = client.post(APPLY + "?include_metadata=true", json=body)
    assert rich.status_code == 200, rich.text
    rows = rich.json()["chunks"]
    plain = client.post(APPLY, json=body).json()
    assert plain["chunks"] == [row["text"] for row in rows]
    assert all(row["metadata"]["detected_language"] == "en" for row in rows)
    if merge:
        assert plain["chunks"] == ["alpha beta|gamma delta"]
        md = rows[0]["metadata"]
        assert md["offsets_valid"] is False and md.get("start_offset") is None and md.get("end_offset") is None
        sources = md["source_chunks"]
    else:
        sources = [row["metadata"] for row in rows]
    assert all("ancestry_titles" in source for source in sources)
    assert [body["text"][s["start_offset"] : s["end_offset"]] for s in sources] == ["alpha beta", "gamma delta"]


@pytest.mark.parametrize(
    "override", [{"method": "words", "max_size": 3, "overlap": 0}, {"method": "words", "max_size": 3}]
)
def test_chunk_text_runs_real_override_once(catalog, no_fallback, monkeypatch, override):
    client, save = catalog
    save(
        preprocessing=[{"type": "clean_markdown", "params": {"remove_formatting": True}}, {"type": "detect_language"}],
        chunking={"method": "rolling_summarize", "config": {"max_size": 100, "overlap": 0}},
        postprocessing=[{"type": "format_chunks", "params": {"template": "<{chunk}>"}}],
    )
    calls = []
    original = Chunking.Chunker.chunk_text

    def count(self, *args, **kwargs):
        calls.append(kwargs.get("method"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Chunking.Chunker, "chunk_text", count)
    response = client.post(
        "/chunk_text", json={"text_content": "**one** two three four", "options": {"template_name": NAME, **override}}
    )
    assert response.status_code == 200, response.text
    assert calls == ["words"]
    data = response.json()
    assert [row["text"] for row in data["chunks"]] == ["<one two three>", "<four>"]
    assert data["applied_options"]["max_size"] == 3
    for i, row in enumerate(data["chunks"]):
        md = row["metadata"]
        assert (md["chunk_index"], md["chunk_method"], md["detected_language"]) == (i, "words", "en")
        assert (md["template_applied"], md["template_version"]) == (NAME, 1)


@pytest.mark.parametrize("kind,status", [("missing", 503), ("unreadable", 500), ("malformed", 400)])
def test_chunk_text_fails_closed_for_db_and_template_errors(catalog, no_fallback, kind, status):
    client, save = catalog
    if kind == "malformed":
        save(preprocessing=[])
    else:
        db = None if kind == "missing" else Mock()
        if db is not None:
            db.get_chunking_template.side_effect = RuntimeError("private storage detail")
        client.app.dependency_overrides[chunking.try_get_media_db_for_user] = lambda: db
    response = client.post("/chunk_text", json={"text_content": TEXT, "options": {"template_name": NAME}})
    assert response.status_code == status, response.text
    assert "private storage detail" not in response.text


def test_missing_name_still_uses_regular_options(catalog):
    client, _ = catalog
    response = client.post(
        "/chunk_text", json={"text_content": TEXT, "options": {"template_name": NAME, "max_size": 4, "overlap": 0}}
    )
    assert response.status_code == 200, response.text
    assert [row["text"] for row in response.json()["chunks"]] == ["one two three four", "five six seven"]


@pytest.mark.parametrize("kind,status", [("missing", 503), ("failure", 400), ("ok", 200)])
def test_rolling_override_uses_one_provider_and_closes_runtime(catalog, no_fallback, monkeypatch, kind, status):
    client, save = catalog
    save(chunking={"method": "words", "config": {"max_size": 10, "overlap": 0}})
    snapshot = {"llm_api_settings": {"default_api": "openai"}, "openai_api": {"model": "summary-model"}}
    handle = SimpleNamespace(
        provider="openai",
        api_key=None if kind == "missing" else "placeholder",
        app_config=snapshot,
        credentials_resolved=True,
    )
    runtime = provider_credential_runtime.ProviderCredentialRuntime
    mark = AsyncMock()
    close = AsyncMock()
    analyze = Mock(return_value="template result" if kind == "ok" else "")
    monkeypatch.setattr(byok_helpers, "load_server_config_snapshot", lambda: snapshot)
    monkeypatch.setattr(runtime, "resolve", AsyncMock(return_value=handle))
    monkeypatch.setattr(runtime, "mark_used", mark)
    monkeypatch.setattr(runtime, "close", close)
    monkeypatch.setattr(Summarization_General_Lib, "analyze", analyze)
    body = {"text_content": "A single sentence.", "options": {"template_name": NAME, "method": "rolling_summarize"}}
    response = client.post("/chunk_text", json=body)
    assert response.status_code == status, response.text
    assert analyze.call_count == int(kind != "missing")
    assert mark.await_count == int(kind == "ok")
    close.assert_awaited_once()
    if kind == "ok":
        assert response.json()["chunks"][0]["text"] == "template result"


def test_public_method_parameter_overrides_stored_native_spelling(catalog, no_fallback):
    client, save = catalog
    save(chunking={"method": "json", "config": {"max_size": 2, "overlap": 0, "chunkable_key": "data"}})
    body = {
        "text_content": json.dumps({"data": [0], "items": [1, 2, 3, 4]}),
        "options": {"template_name": NAME, "json_chunkable_data_key": "items"},
    }
    response = client.post("/chunk_text", json=body)
    assert response.status_code == 200, response.text
    assert [json.loads(row["text"])["items"] for row in response.json()["chunks"]] == [[1, 2], [3, 4]]


def test_postprocess_overlap_retains_distinct_sources_and_section_catalog(catalog):
    client, save = catalog
    save(
        preprocessing=[{"operation": "extract_sections"}, {"operation": "normalize_whitespace"}],
        chunking={"method": "words", "config": {"max_size": 2, "overlap": 0, "hierarchical": True}},
        postprocessing=[
            {"type": "add_overlap", "params": {"size": 1}},
            {"type": "add_metadata", "params": {"prefix": "{index}:"}},
        ],
    )
    response = client.post(
        APPLY + "?include_metadata=true", json={"template_name": NAME, "text": "# Heading\n\n\nAlpha beta gamma delta"}
    )
    assert response.status_code == 200, response.text
    rows = response.json()["chunks"]
    first, last = rows[0]["metadata"], rows[-1]["metadata"]
    assert first["sections"] == [{"title": "Heading", "position": 0}]
    assert last["sections_chunk_index"] == 0 and "sections" not in last
    assert last["offset_reference"] == "preprocessed"
    assert last["offsets_valid"] is False
    assert len(last["source_chunks"]) == 2
    assert all("source_chunks" not in source for source in last["source_chunks"])


def test_missing_template_validates_ordinary_overlap_before_dispatch(catalog, no_fallback):
    client, _ = catalog
    body = {"text_content": TEXT, "options": {"template_name": NAME, "max_size": 3}}
    response = client.post("/chunk_text", json=body)
    assert response.status_code == 422 and response.json()["detail"]


def test_unset_template_overlap_is_clamped_once_before_reporting(catalog):
    client, save = catalog
    save(chunking={"method": "words", "config": {"max_size": 3}})
    response = client.post(
        "/chunk_text", json={"text_content": "one two three four", "options": {"template_name": NAME}}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["applied_options"]["overlap"] == 2
    assert data["chunks"][1]["text"] == "two three four"


def test_apply_explicit_none_overrides_preserve_aliases_clamp_and_engine(catalog):
    """Explicit None values in override_options must not break alias sync, overlap clamp, or sibling keys."""
    client, save = catalog
    save(
        chunking={
            "method": "json",
            "config": {"max_size": 20, "overlap": 10, "chunkable_key": "items", "engine": "heuristic"},
        }
    )
    source = json.dumps({"data": [0], "items": [1, 2, 3, 4]})
    response = client.post(
        APPLY,
        json={
            "template_name": NAME,
            "text": source,
            "override_options": {
                "max_size": 3,
                "overlap": None,
                "json_chunkable_data_key": None,
                "engine": None,
                "proposition_engine": "llm",
            },
        },
    )
    assert response.status_code == 200, response.text
    applied = response.json()["metadata"]["applied_options"]
    assert applied["max_size"] == 3
    assert applied["overlap"] == 2
    assert applied["json_chunkable_data_key"] == "items"
    assert applied["proposition_engine"] == "llm"
    # The template must select the saved key and follow the strategy's window boundaries.
    expected = JSONChunkingStrategy().chunk(source, max_size=3, overlap=2, chunkable_key="items")
    chunks = [json.loads(row) for row in response.json()["chunks"]]
    assert [row["items"] for row in chunks[:2]] == [[1, 2, 3], [2, 3, 4]]
    assert chunks == [json.loads(row) for row in expected]


def test_saved_native_alias_and_plain_postprocess_metadata_agree(catalog, no_fallback):
    """Saved strategy-native aliases canonicalize into applied_options and plain postprocess keeps non-hierarchical metadata."""
    client, save = catalog
    save(
        chunking={
            "method": "json",
            "config": {"max_size": 2, "overlap": 0, "chunkable_key": "data"},
            "params": {"json_chunkable_data_key": "items"},
        },
        postprocessing=[{"type": "format_chunks", "params": {"template": "[{chunk}]"}}],
    )
    source = json.dumps({"data": [0], "items": [1, 2, 3, 4]})
    response = client.post("/chunk_text", json={"text_content": source, "options": {"template_name": NAME}})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["applied_options"]["json_chunkable_data_key"] == "items"
    assert all("source_chunks" not in row["metadata"] for row in data["chunks"])
    assert [row["text"] for row in data["chunks"]][0].startswith("[")


def test_template_rejects_bool_overlap_explicit_excess_overlap_and_reserved_keys_safely(catalog):
    """Saved nulls, reserved kwargs, invalid saved LLM steps, and explicit overlap >= max_size behave cleanly."""
    client, save = catalog
    save(
        chunking={
            "method": "words",
            "config": {"max_size": 4, "overlap": None, "template": "ignored-reserved", "text": "ignored-reserved"},
        }
    )
    ok = client.post(APPLY, json={"template_name": NAME, "text": TEXT})
    assert ok.status_code == 200, ok.text
    assert ok.json()["metadata"]["applied_options"]["overlap"] == 3

    too_big = client.post(APPLY, json={"template_name": NAME, "text": TEXT, "override_options": {"overlap": 4}})
    assert too_big.status_code == 400

    bool_size = client.post(APPLY, json={"template_name": NAME, "text": TEXT, "override_options": {"max_size": True}})
    assert bool_size.status_code == 400


def test_saved_invalid_llm_step_options_return_422_and_non_words_template_allows_equal_pair(catalog, no_fallback):
    client, save = catalog
    save(
        chunking={
            "method": "words",
            "config": {"max_size": 10, "overlap": 0, "llm_options_for_internal_steps": {"max_tokens_per_step": -5}},
        }
    )
    bad = client.post("/chunk_text", json={"text_content": TEXT, "options": {"template_name": NAME}})
    assert bad.status_code == 422
    assert "LLM step" in bad.json()["detail"]

    # Non-words template with omitted request method must not fail pre-template 'words' overlap validation.
    client.app.dependency_overrides[chunking.try_get_media_db_for_user]().create_chunking_template(
        name="xml-tpl",
        template_json=json.dumps({"chunking": {"method": "xml", "config": {"max_size": 2, "overlap": 0}}}),
        user_id="1",
    )
    xml_resp = client.post(
        "/chunk_text",
        json={"text_content": "<root><a>one</a><b>two</b></root>", "options": {"template_name": "xml-tpl", "max_size": 2, "overlap": 2}},
    )
    assert xml_resp.status_code == 200, xml_resp.text
    xml_body = xml_resp.json()
    assert xml_body["applied_options"]["method"] == "xml"
    assert xml_body["chunks"]


@given(
    chunks=st.lists(st.text(max_size=8), max_size=20),
    min_size=st.integers(0, 15),
    separator=st.sampled_from(["", " ", " / "]),
)
def test_merge_grouping_preserves_original_text_semantics(chunks, min_size, separator):
    expected = []
    pending = ""
    for chunk in chunks:
        if not pending:
            pending = chunk
        elif len(pending) < min_size:
            pending += separator + chunk
        else:
            expected.append(pending)
            pending = chunk
    if pending:
        expected.append(pending)
    assert TemplateProcessor()._merge_small(chunks, {"min_size": min_size, "separator": separator}) == expected
