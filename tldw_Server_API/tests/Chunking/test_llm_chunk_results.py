"""LLM chunk text, provenance and provider request contracts at their normal boundaries."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import chunking, chunking_templates
from tldw_Server_API.app.core.Chunking import chunk_for_embedding, improved_chunking_process
from tldw_Server_API.app.core.Chunking.exceptions import ProcessingError
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as analyzer
from tldw_Server_API.app.core.Provider_Credentials import byok_helpers

SOURCE = "Dr.   Gray filed notes.\n\nAnother report arrived."
SENTENCES = ["Dr.   Gray filed notes.", "Another report arrived."]


@pytest.fixture
def recorded_route(monkeypatch):
    requests = []
    config = {
        "llm_api_settings": {"default_api": "ollama", "default_api_for_tasks": "ollama"},
        "ollama_api": {
            "model": "general",
            "model_for_summarization": "selected",
            "max_tokens_for_summarization_step": "52",
        },
    }

    class Adapter:
        def chat(self, request, timeout=None):
            requests.append(request)
            if "simulate outage" in request["messages"][0]["content"]:
                raise RuntimeError("ordinary upstream issue")
            content = f"Generated result number {len(requests)}."
            if "propositions" in request["messages"][0]["content"].lower():
                content = json.dumps([content])
            return {"choices": [{"message": {"content": content}}]}

    registry = SimpleNamespace(get_adapter=lambda provider: Adapter() if provider == "ollama" else None)
    monkeypatch.setattr(analyzer, "get_registry", lambda: registry)
    monkeypatch.setattr(byok_helpers, "load_server_config_snapshot", lambda: config)
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides

    class Override:
        def enforce(self, *_args, **_kwargs):
            pass

        def ensure_healthy(self):
            pass

        def server_fallback(self, base_fallback=None):
            return base_fallback

    monkeypatch.setattr(llm_provider_overrides, "capture_provider_override_call_snapshot", lambda _provider: Override())
    app = FastAPI()
    app.include_router(chunking.chunking_router)
    app.include_router(chunking_templates.router)
    templates = {}
    app.dependency_overrides[try_get_media_db_for_user] = lambda: SimpleNamespace(
        get_chunking_template=lambda *, name, owner_user_id: templates[name]
    )
    app.dependency_overrides[chunking_templates.get_media_db_for_user] = app.dependency_overrides[
        try_get_media_db_for_user
    ]
    with TestClient(app, headers={"X-API-KEY": get_settings().SINGLE_USER_API_KEY}) as client:

        def submit(
            kind,
            method,
            text=SOURCE,
            *,
            template_engine=None,
            preprocess=False,
            use_default=False,
            shape="config",
            overrides=None,
            bare_template=False,
            malformed_settings=False,
        ):
            options = {
                "method": method,
                "max_size": 1,
                "overlap": 0,
                "proposition_engine": "llm",
                "llm_options_for_internal_steps": {"max_tokens_per_step": 37, "temperature": 0.0},
            }
            if use_default:
                del options["llm_options_for_internal_steps"]["max_tokens_per_step"]
            if kind == "json":
                options.update(overrides or {})
            if kind == "file":
                return client.post(
                    "/chunk_file",
                    files={"file": ("notes.txt", text)},
                    data={
                        "method": method,
                        "max_size": 1,
                        "overlap": 0,
                        "proposition_engine": (overrides or {}).get("proposition_engine", "llm"),
                        "llm_step_max_tokens": 37,
                        "llm_step_temperature": 0.0,
                    },
                )
            if kind in ("template", "apply"):
                stored_options = dict(options)
                if bare_template:
                    stored_options.pop("llm_options_for_internal_steps")
                if template_engine:
                    stored_options.pop("proposition_engine")
                    stored_options["engine"] = template_engine
                if malformed_settings:
                    stored_options["llm_options_for_internal_steps"] = "invalid settings"
                spec = {"chunking": {"method": method, shape: stored_options}}
                if shape == "params":
                    spec["chunking"]["config"] = {
                        "engine": "heuristic",
                        "llm_options_for_internal_steps": {"max_tokens_per_step": 4},
                    }
                if preprocess:
                    spec["preprocessing"] = [{"type": "normalize_whitespace"}]
                templates["example"] = {
                    "name": "example",
                    "description": "",
                    "tags": [],
                    "version": 1,
                    "template_json": json.dumps(spec),
                }
                if kind == "apply":
                    return client.post(
                        "/chunking/templates/apply?include_metadata=true",
                        json={
                            "template_name": "example",
                            "text": text,
                            "override_options": overrides or {},
                        },
                    )
                options = {"template_name": "example", **(overrides or {})}
            return client.post("/chunk_text", json={"text_content": text, "options": options})

        yield submit, requests


@pytest.mark.parametrize("kind", ["json", "file", "template"])
@pytest.mark.parametrize("method", ["rolling_summarize", "propositions"])
def test_generated_provider_results(recorded_route, method, kind):
    submit, requests = recorded_route
    response = submit(kind, method)
    assert response.status_code == 200, response.text
    chunks = response.json()["chunks"]
    segments = SENTENCES if method == "rolling_summarize" else [SOURCE]
    assert [chunk["text"] for chunk in chunks] == [f"Generated result number {i}." for i in range(1, len(segments) + 1)]
    assert [(r["model"], r.get("max_tokens"), r["temperature"]) for r in requests] == [("selected", 37, 0.0)] * len(
        segments
    )
    if method == "rolling_summarize":
        assert [SOURCE[c["metadata"]["start_index"] : c["metadata"]["end_index"]] for c in chunks] == segments


@pytest.mark.parametrize("kind", ["json", "file", "template"])
@pytest.mark.parametrize("method", ["rolling_summarize", "propositions"])
def test_adapter_failure_is_not_indexable(recorded_route, method, kind):
    submit, requests = recorded_route
    response = submit(kind, method, text="Before event. Please simulate outage. Later item.")
    assert response.status_code == 400
    assert "ordinary upstream issue" not in response.text
    assert len(requests) == (2 if method == "rolling_summarize" else 1)


@pytest.mark.parametrize("entry", ["ingestion", "embedding"])
def test_rolling_index_text_and_offsets(entry):
    def callback(*args):
        return "A separate provider summary."

    opts = {"method": "rolling_summarize", "max_size": 1, "overlap": 0}
    if entry == "embedding":
        chunks = chunk_for_embedding(SOURCE, "notes.txt", **opts, llm_call_func=callback)
        assert all("A separate provider summary." in c["text_for_embedding"] for c in chunks)
        lo, hi = "start_char", "end_char"
    else:
        chunks = improved_chunking_process(SOURCE, opts, llm_call_func=callback)
        lo, hi = "start_index", "end_index"
    assert [chunk["text"] for chunk in chunks] == ["A separate provider summary."] * 2
    assert [SOURCE[c["metadata"][lo] : c["metadata"][hi]] for c in chunks] == SENTENCES


def test_raw_rolling_or_extractive_text_is_source_slice():
    opts = {"method": "rolling_summarize", "max_size": 1, "overlap": 0, "align_text_to_source": True}
    raw = improved_chunking_process(SOURCE, opts, llm_call_func=lambda *args: "Generated.")
    assert [c["text"] for c in raw] == SENTENCES
    assert [c["metadata"]["word_count"] for c in raw] == [len(s.split()) for s in SENTENCES]
    words = improved_chunking_process(SOURCE, {"method": "words", "max_size": 2, "overlap": 0})
    assert all(c["text"] == SOURCE[c["metadata"]["start_index"] : c["metadata"]["end_index"]] for c in words)


@pytest.mark.parametrize("kind", ["template", "apply"])
@pytest.mark.parametrize("shape", ["config", "params"])
@pytest.mark.parametrize("method", ["rolling_summarize", "propositions"])
def test_saved_template_shapes_execute_with_selected_provider(recorded_route, kind, shape, method):
    submit, requests = recorded_route
    response = submit(kind, method, shape=shape)
    assert response.status_code == 200, response.text
    expected = 2 if method == "rolling_summarize" else 1
    assert [c["text"] for c in response.json()["chunks"]] == [
        f"Generated result number {i + 1}." for i in range(expected)
    ]
    assert [(r["model"], r["max_tokens"], r["temperature"]) for r in requests] == [("selected", 37, 0.0)] * expected


@pytest.mark.parametrize("kind", ["template", "apply"])
@pytest.mark.parametrize(("saved", "requested"), [("llm", "heuristic"), ("heuristic", "llm")])
def test_explicit_engine_override_wins_across_aliases(recorded_route, kind, saved, requested):
    submit, requests = recorded_route
    response = submit(
        kind, "propositions", template_engine=saved, shape="params", overrides={"proposition_engine": requested}
    )
    assert response.status_code == 200, response.text
    assert len(requests) == int(requested == "llm")


def test_apply_route_uses_authenticated_credentials_and_validated_step_options(recorded_route):
    submit, requests = recorded_route
    response = submit(
        "apply",
        "propositions",
        overrides={
            "llm_options_for_internal_steps": {
                "provider": "unconfigured",
                "model": "not-selected",
                "api_key": "ignored",
                "max_tokens_per_step": 18,
                "temperature": 0.4,
            }
        },
    )
    assert response.status_code == 200, response.text
    assert [(r["model"], r["max_tokens"], r["temperature"]) for r in requests] == [("selected", 18, 0.4)]
    assert requests[0]["api_key"] != "ignored"


def test_apply_rejects_implicit_provider_override_on_a_bare_template(recorded_route):
    submit, requests = recorded_route
    response = submit(
        "apply",
        "propositions",
        bare_template=True,
        overrides={
            "llm_options_for_internal_steps": {"provider": "unconfigured", "api_key": "ignored"},
        },
    )
    assert response.status_code == 200, response.text
    assert [r["model"] for r in requests] == ["selected"]


@pytest.mark.parametrize("kind", ["template", "apply"])
def test_invalid_saved_llm_settings_never_fall_back_to_another_method(recorded_route, kind):
    submit, requests = recorded_route
    response = submit(kind, "rolling_summarize", malformed_settings=True)
    assert response.status_code == 422
    assert requests == []


def test_server_configured_output_budget_is_an_integer(recorded_route):
    submit, requests = recorded_route
    assert submit("json", "rolling_summarize", use_default=True).status_code == 200
    assert [r["max_tokens"] for r in requests] == [52, 52]


def test_template_request_engine_controls_the_actual_provider(recorded_route):
    submit, requests = recorded_route
    response = submit("template", "propositions", template_engine="heuristic", overrides={"proposition_engine": "llm"})
    assert response.status_code == 200, response.text
    assert len(requests) == 1
    assert response.json()["chunks"][0]["text"] == "Generated result number 1."


def test_changed_template_source_does_not_claim_original_offsets(recorded_route):
    submit, requests = recorded_route
    response = submit("template", "rolling_summarize", preprocess=True)
    assert response.status_code == 200, response.text
    assert len(requests) == 2
    for chunk in response.json()["chunks"]:
        assert chunk["metadata"]["offsets_valid"] is False
        assert "start_index" not in chunk["metadata"]


def test_legacy_analyzer_receives_required_model_keyword_and_never_indexes_an_error():
    from tldw_Server_API.app.core.Chunking.strategies.propositions import PropositionChunkingStrategy

    calls = []

    def legacy(*args, model_override):
        calls.append(model_override)
        return "Error: temporary issue"

    strategy = PropositionChunkingStrategy(llm_call_func=legacy)
    chunks = strategy.chunk_with_metadata("Some original facts.", max_size=1, engine="llm")
    assert calls == [None]
    assert [chunk.text for chunk in chunks] == ["Some original facts."]
    assert chunks[0].metadata.options["engine"] == "heuristic"


def test_ordinary_process_text_preserves_rolling_source():
    from tldw_Server_API.app.core.Chunking import Chunker

    chunks = Chunker().process_text(
        SOURCE, {"method": "rolling_summarize", "max_size": 1, "overlap": 0}, llm_call_func=lambda *args: "Generated."
    )
    assert [c["text"] for c in chunks] == ["Generated.", "Generated."]
    assert [SOURCE[c["metadata"]["start_offset"] : c["metadata"]["end_offset"]] for c in chunks] == SENTENCES


def test_legacy_proposition_kwargs_keep_default_model():
    from tldw_Server_API.app.core.Chunking.strategies.propositions import PropositionChunkingStrategy

    def legacy(*args, **kwargs):
        assert kwargs["model_override"] is None
        return '["A generated claim."]'

    strategy = PropositionChunkingStrategy(llm_call_func=legacy)
    assert strategy.chunk("Initial content.", max_size=1, engine="llm") == ["A generated claim."]


def test_overlapping_rolling_windows_only_call_for_new_source():
    source = "First observation. Second observation. Third observation."
    prompts = []

    def callback(_provider, prompt, *args):
        prompts.append(prompt)
        return f"Summary {len(prompts)}."

    chunks = improved_chunking_process(
        source, {"method": "rolling_summarize", "max_size": 2, "overlap": 1}, llm_call_func=callback
    )
    assert [c["text"] for c in chunks] == ["Summary 1.", "Summary 2."]
    assert [source[c["metadata"]["start_index"] : c["metadata"]["end_index"]] for c in chunks] == [
        "First observation. Second observation.",
        "Second observation. Third observation.",
    ]
    assert len(prompts) == 2 and "Summary 1." in prompts[1]


@pytest.mark.parametrize(
    "operation",
    [
        {"type": "filter_empty", "params": {"min_length": 1}},
        {"type": "format_chunks", "params": {"template": "{index}: {chunk}"}},
        {"type": "merge_small", "params": {"min_size": 100}},
    ],
)
def test_postprocessing_preserves_mapped_rolling_provenance(operation):
    from tldw_Server_API.app.core.Chunking import Chunker
    from tldw_Server_API.app.core.Chunking.templates import ChunkingTemplate, TemplateProcessor, TemplateStage

    chunker = Chunker(llm_call_func=lambda *args: "Repeated summary.")
    spec = ChunkingTemplate(
        name="postprocess",
        description="",
        base_method="rolling_summarize",
        stages=[
            TemplateStage("chunk", [{"method": "rolling_summarize", "config": {"max_size": 1, "overlap": 0}}]),
            TemplateStage("postprocess", [operation]),
        ],
    )
    chunks = TemplateProcessor(chunker=chunker).process_template(SOURCE, spec)
    if operation["type"] == "merge_small":
        assert len(chunks) == 1
        assert chunks[0]["metadata"] == {"offsets_valid": False}
    else:
        assert [SOURCE[c["metadata"]["start_index"] : c["metadata"]["end_index"]] for c in chunks] == SENTENCES


def test_merge_preserves_unmerged_chunk_provenance():
    from tldw_Server_API.app.core.Chunking import Chunker
    from tldw_Server_API.app.core.Chunking.templates import ChunkingTemplate, TemplateProcessor, TemplateStage

    source = "A report. Next report. Final report."
    summaries = iter(["First substantial observation.", "A.", "B."])
    chunker = Chunker(llm_call_func=lambda *args: next(summaries))
    spec = ChunkingTemplate(
        name="merge",
        description="",
        base_method="rolling_summarize",
        stages=[
            TemplateStage("chunk", [{"method": "rolling_summarize", "config": {"max_size": 1, "overlap": 0}}]),
            TemplateStage("postprocess", [{"type": "merge_small", "params": {"min_size": 10}}]),
        ],
    )
    first, merged = TemplateProcessor(chunker=chunker).process_template(source, spec)
    assert first["metadata"] == {"start_index": 0, "end_index": len("A report.")}
    assert merged["metadata"] == {"offsets_valid": False}


def test_repeated_generated_claims_have_distinct_stable_index_ids():
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    opts = {
        "method": "propositions",
        "max_size": 1,
        "overlap": 0,
        "proposition_engine": "llm",
        "llm_call_func": lambda *args: '["First reported observation.", "First reported observation."]',
    }
    chunks = chunk_for_embedding(SOURCE, "notes.txt", **opts)
    ids = [chunk["metadata"]["chunk_uid"] for chunk in chunks]
    assert len(set(ids)) == 2
    assert [chunk["metadata"]["chunk_uid"] for chunk in chunk_for_embedding(SOURCE, "notes.txt", **opts)] == ids
    kept, duplicates = ChromaDBManager._dedupe_text_chunks(None, chunks)
    assert len(kept) == 1 and duplicates == {ids[1]: ids[0]}
    assert kept[0]["metadata"].get("duplicate_of") != ids[0]


def test_missing_rolling_provider_fails_closed():
    with pytest.raises(ProcessingError, match="unavailable"):
        improved_chunking_process(SOURCE, {"method": "rolling_summarize", "max_size": 1, "overlap": 0})


@pytest.mark.parametrize("entry", ["json", "file", "ingest", "embedding", "plain", "template", "apply", "processor"])
@pytest.mark.parametrize("engine", ["spacy", "auto", "heuristic", "llm"])
def test_proposition_engine_and_provenance(recorded_route, monkeypatch, entry, engine):
    from tldw_Server_API.app.core.Chunking.strategies.propositions import PropositionChunkingStrategy

    submit, requests = recorded_route
    calls = []
    text = "Clouds   gather. Rain falls."
    opts = {"method": "propositions", "max_size": 1, "overlap": 0, "proposition_engine": engine}

    def spacy(self, source, aggressiveness, min_prop_len):
        calls.append("spacy")
        return [(0, len(source))]

    def heuristic(self, text, aggressiveness, min_prop_len):
        calls.append("heuristic")
        return [(0, 16), (17, len(text))]

    def generate(*args, **kwargs):
        calls.append("llm")
        return json.dumps(["Generated result number 1."])

    monkeypatch.setattr(PropositionChunkingStrategy, "_propositions_via_spacy", spacy)
    monkeypatch.setattr(PropositionChunkingStrategy, "_proposition_spans_with_offsets", heuristic)
    lo, hi = "start_index", "end_index"
    effective = "spacy" if engine == "auto" else engine
    expected = {
        "spacy": [text],
        "heuristic": ["Clouds   gather.", "Rain falls."],
        "llm": ["Generated result number 1."],
    }[effective]
    if entry == "plain":
        strategy = PropositionChunkingStrategy(llm_call_func=generate)
        assert strategy.chunk(text, **opts) == [" ".join(x.split()) for x in expected]
        assert calls == [effective]
        return
    if entry == "processor":
        from tldw_Server_API.app.core.Chunking import Chunker

        chunks = Chunker(llm_call_func=generate).process_text(text, opts)
        lo, hi = "start_offset", "end_offset"
    elif entry == "ingest":
        chunks = improved_chunking_process(text, opts, llm_call_func=generate)
    elif entry == "embedding":
        chunks = chunk_for_embedding(text, "sample.txt", llm_call_func=generate, **opts)
        lo, hi = "start_char", "end_char"
    else:
        response = submit(entry, "propositions", text, overrides=opts)
        assert response.status_code == 200, response.text
        chunks = response.json()["chunks"]
    assert calls + ["llm"] * len(requests) == [effective]
    assert [item["text"] for item in chunks] == expected
    for item in chunks:
        md = item["metadata"]
        assert (md["requested_engine"], md["engine"]) == (engine, effective)
        assert md["offsets_valid"] is (engine != "llm")
        if engine == "llm":
            assert md.get(lo) is None and md.get(hi) is None
        else:
            assert text[md[lo] : md[hi]] == item["text"]


@pytest.mark.parametrize("engine", ["auto", "spacy", "llm"])
def test_missing_extractor_reports_actual_fallback(engine, monkeypatch):
    from tldw_Server_API.app.core.Chunking.strategies.propositions import PropositionChunkingStrategy

    def unavailable(*args, **kwargs):
        raise RuntimeError("mock spaCy pipeline unavailable")

    monkeypatch.setattr(PropositionChunkingStrategy, "_propositions_via_spacy", unavailable)
    result = improved_chunking_process(SOURCE, {"method": "propositions", "proposition_engine": engine})
    assert result
    for chunk in result:
        md = chunk["metadata"]
        assert (md["requested_engine"], md["engine"]) == (engine, "heuristic")
        assert SOURCE[md["start_index"] : md["end_index"]] == chunk["text"]


@pytest.mark.parametrize("engine", ["heuristic", "llm"])
@pytest.mark.parametrize("count", [2, 4, 5])
def test_proposition_windows_stop_at_final_claim(engine: str, count: int) -> None:
    """A retained overlap must never create another result without a new claim."""
    from tldw_Server_API.app.core.Chunking.strategies.propositions import PropositionChunkingStrategy

    sentences = [f"Example number {i} is meaningful." for i in range(count)]
    strategy = PropositionChunkingStrategy(llm_call_func=lambda *args, **kwargs: json.dumps(sentences))
    rows = strategy.chunk_with_metadata(" ".join(sentences), 4, 3, engine=engine)
    assert [row.metadata.options["engine"] for row in rows] == [engine] * max(1, count - 3)
    assert [row.metadata.overlap_with_next for row in rows] == ([3] if count == 5 else []) + [0]
    assert rows[-1].text.endswith(sentences[-1])


def test_propositions_via_spacy_preserves_exact_source_offsets(monkeypatch):
    import sys
    import types

    from tldw_Server_API.app.core.Chunking.strategies.propositions import PropositionChunkingStrategy

    class _FakeToken:
        def __init__(self, text: str, dep: str, start: int):
            self.text = text
            self.dep_ = dep
            self.start_char = start

    class _FakeSpan:
        def __init__(self, full: str, tokens: list[_FakeToken], start_char: int, end_char: int):
            self._full = full
            self._tokens = tokens
            self.start_char = start_char
            self.end_char = end_char
            self.text = full[start_char:end_char]

        def __iter__(self):
            return iter(self._tokens)

        def __getitem__(self, item):
            sliced = self._tokens[item]
            if not sliced:
                return _FakeSpan(self._full, [], self.start_char, self.start_char)
            lo = sliced[0].start_char
            hi = sliced[-1].start_char + len(sliced[-1].text)
            return _FakeSpan(self._full, sliced, lo, hi)

    # 1) Parser branch: subordinate marker + repeated spaces + short trailing clause merged
    text_parser = "Alice   reads  books  because  she  learns  so  well."
    words = [
        ("Alice", "nsubj"),
        ("reads", "ROOT"),
        ("books", "dobj"),
        ("because", "mark"),
        ("she", "nsubj"),
        ("learns", "advcl"),
        ("so", "mark"),
        ("well.", "advmod"),
    ]
    pos = 0
    toks = []
    for word, dep in words:
        idx = text_parser.index(word, pos)
        toks.append(_FakeToken(word, dep, idx))
        pos = idx + len(word)
    sent_parser = _FakeSpan(text_parser, toks, 0, len(text_parser))

    class _ParserNLP:
        def has_pipe(self, name: str) -> bool:
            return name == "parser"

        def __call__(self, _text: str):
            return types.SimpleNamespace(sents=[sent_parser])

    fake_spacy = types.ModuleType("spacy")
    fake_spacy.load = lambda _name: _ParserNLP()
    monkeypatch.setitem(sys.modules, "spacy", fake_spacy)

    strategy = PropositionChunkingStrategy()
    spans = strategy._propositions_via_spacy(text_parser, aggressiveness=1, min_prop_len=12)
    assert len(spans) == 2
    assert [text_parser[lo:hi] for lo, hi in spans] == [
        "Alice   reads  books",
        "because  she  learns  so  well.",
    ]

    # 2) Sentencizer-only fallback branch: shifts sentence-local offsets by sent.start_char
    text_sent = "   First fact is clear.   Second fact is also clear."
    s1_start = text_sent.index("First")
    s1_end = text_sent.index("clear.") + len("clear.")
    s2_start = text_sent.index("Second")
    s2_end = len(text_sent)

    class _BlankNLP:
        def has_pipe(self, name: str) -> bool:
            return name == "sentencizer"

        def add_pipe(self, _name: str) -> None:
            return None

        def __call__(self, _text: str):
            return types.SimpleNamespace(
                sents=[
                    _FakeSpan(text_sent, [_FakeToken("First", "", s1_start)], s1_start, s1_end),
                    _FakeSpan(text_sent, [_FakeToken("Second", "", s2_start)], s2_start, s2_end),
                ]
            )

    def _missing_model(_name: str):
        raise OSError("model not installed")

    fake_spacy.load = _missing_model
    fake_spacy.blank = lambda _lang: _BlankNLP()
    fallback_spans = strategy._propositions_via_spacy(text_sent, aggressiveness=1, min_prop_len=5)
    assert [text_sent[lo:hi] for lo, hi in fallback_spans] == [
        "First fact is clear.",
        "Second fact is also clear.",
    ]
