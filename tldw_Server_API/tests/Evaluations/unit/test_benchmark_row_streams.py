"""Exercise registered benchmark sources, typed rows and bounded reads without the network."""

import asyncio
import csv
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import benchmark_api as legacy
from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_benchmarks as unified
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Evaluations import benchmark_loaders as loaders
from tldw_Server_API.app.core.Evaluations import benchmark_registry, benchmark_utils, evaluation_manager
from tldw_Server_API.app.core.Evaluations.cli.benchmark_cli import benchmark_group
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import BoundedDaemonPool

pytestmark = pytest.mark.unit
_URL = "https://8.8.8.8/data"
_USER = User(id=7, username="bench", is_active=True, roles=["admin"])


@pytest.fixture
def registry(monkeypatch, tmp_path):
    instance = benchmark_registry.BenchmarkRegistry()
    monkeypatch.setattr(benchmark_registry, "_registry", instance)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("EGRESS_ALLOWLIST", "8.8.8.8")
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: []))
    for module in (legacy, unified):
        monkeypatch.setattr(module, "enforce_llm_quota_on_own_key", AsyncMock(return_value=None))
    return instance


@pytest.fixture
def serve(monkeypatch, registry):
    """Inject transport below the central HTTP helpers and observe each body read."""

    def install(chunks):
        reads = []
        closed = []

        class Body(httpx.SyncByteStream):
            def __iter__(self):
                for index, chunk in enumerate(chunks):
                    reads.append(index)
                    yield chunk

            def close(self):
                closed.append(True)

        def handler(request):
            return httpx.Response(200, headers={"Content-Type": "application/json"}, stream=Body())

        def client(**kwargs):
            return httpx.Client(transport=httpx.MockTransport(handler))

        monkeypatch.setattr(http_client, "create_client", client)
        monkeypatch.setattr(http_client, "_get_httpx_client", client)
        return reads, closed

    return install


@pytest.mark.parametrize("key", ["data", "items", "questions", "examples", "samples", "dataset"])
def test_local_and_http_envelopes_match(tmp_path, serve, registry, key):
    rows = [{"problem": "first", "answer": "one"}, {"problem": "next", "answer": "two"}]
    data = json.dumps({key: rows}).encode()
    path = tmp_path / "test.json"
    path.write_bytes(data)
    serve([data])
    assert benchmark_utils.load_dataset_from_json(str(path)) == rows
    assert benchmark_utils.load_dataset_from_url(_URL + ".json") == rows
    config = registry.get("simpleqa_verified")
    config.dataset_format = "json"
    for source in (str(path), _URL + ".json"):
        config.dataset_source = source
        assert [r["question"] for r in loaders.load_benchmark_dataset(config.name)] == ["first", "next"]


def test_verified_directory_prefers_verified_rows(registry, tmp_path):
    (tmp_path / "other.json").write_text('[{"problem":"other"}]')
    (tmp_path / "verified.csv").write_text("problem,answer,topic\nChoose?,blue,Art\n")
    registry.get("simpleqa_verified").dataset_source = str(tmp_path)
    (row,) = loaders.load_benchmark_dataset("simpleqa_verified", limit=1)
    assert row["question"] == "Choose?"


def test_shaped_custom_row_is_not_remapped(registry, tmp_path):
    path = tmp_path / "shaped.json"
    row = {
        "question": "already shaped",
        "choices": ["red", "blue"],
        "correct_answer": "B",
        "prompt": "old",
        "answer": "A",
    }
    path.write_text(json.dumps([row]))
    registry.get("simple_bench").dataset_source = str(path)
    assert loaders.load_benchmark_dataset("simple_bench", source=str(path)) == [row]


@pytest.mark.parametrize("kind", ["jsonl", "csv"])
def test_filtered_stream_stops_before_unread_tail(kind, serve):
    lines = (
        [b'{"topic":"skip"}\n', b'{"topic":"yes","id":"1"}\n', b'{"topic":"yes","id":"2"}\n']
        if kind == "jsonl"
        else [b"topic,id\nskip,0\n", b"yes,1\n", b"yes,2\n"]
    )
    reads, closed = serve([*lines, b"unread"])
    rows = loaders.load_benchmark_dataset("custom", source=_URL + "." + kind, filter_categories=["yes"], limit=2)
    assert [r["id"] for r in rows] == ["1", "2"]
    assert reads == [0, 1, 2]
    assert closed == [True]


@pytest.mark.parametrize("kind", ["jsonl", "csv"])
def test_large_local_input_only_parses_requested_records(kind, tmp_path):
    path = tmp_path / f"large.{kind}"
    head = '{"domain":"skip"}\n{"domain":"yes","id":"ok"}\n' if kind == "jsonl" else "domain,id\nskip,0\nyes,ok\n"
    with path.open("w") as stream:
        stream.write(head)
        for _ in range(12000):
            stream.write("x" * 128 + "\n")
        stream.write("x" * (csv.field_size_limit() + 1))
    rows = loaders.load_benchmark_dataset("custom", source=str(path), limit=1, filter_categories=["yes"])
    assert rows == [{"domain": "yes", "id": "ok"}]


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
@pytest.mark.parametrize("delimiter", [",", ";"])
def test_quoted_newlines_and_spaces_survive_local_and_streamed_csv(tmp_path, serve, ending, delimiter):
    data = f'question{delimiter}answer{ending}"line 1{delimiter}{ending}line 2"{delimiter}yes{ending}last{delimiter}with spaces  '
    path = tmp_path / "input.csv"
    path.write_bytes(data.encode())
    serve([bytes([byte]) for byte in data.encode()])
    expected = [
        {"question": f"line 1{delimiter}{ending}line 2", "answer": "yes"},
        {"question": "last", "answer": "with spaces  "},
    ]
    for source in (str(path), _URL + ".csv"):
        assert loaders.DatasetLoader.load_csv(source, delimiter) == expected
        assert list(loaders.DatasetLoader.stream_large_file(source, "csv", 1, delimiter=delimiter)) == [
            [expected[0]],
            [expected[1]],
        ]


def test_huggingface_streaming_filters_mapped_fields_and_closes(registry, monkeypatch):
    calls = []
    consumed = []
    closed = []

    def dataset(path, **kwargs):
        calls.append((path, kwargs))
        try:
            for i in range(12000):
                consumed.append(i)
                yield {"question": "Q", "options": ["no", "yes"], "answer_idx": 1, "subject": str(i)}
        finally:
            closed.append(True)

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=dataset))
    config = registry.get("mmlu_pro")
    config.dataset_source = "huggingface://fixture/mmlu"
    config.field_mappings.update(correct_answer="answer_idx", category="subject")
    (item,) = loaders.load_benchmark_dataset("mmlu_pro", limit=1, filter_categories=["1"])
    assert item["correct_answer"] == "B"
    assert consumed == [0, 1]
    assert calls[0][0] == "fixture/mmlu" and calls[0][1]["streaming"]
    assert closed == [True]


@pytest.mark.parametrize("entry", ["unified", "legacy", "cli"])
def test_registered_mmlu_reaches_both_prompts_after_filtering(entry, registry, tmp_path, monkeypatch):
    path = tmp_path / "no-extension"
    rows = [
        {"question": q, "options": [f"option {i}" for i in range(10)], "answer_index": 9, "field": cat}
        for q, cat in [("Skip", "old"), ("Selected", "science")]
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "invalid tail")
    config = registry.get("mmlu_pro")
    config.dataset_source = str(path)
    config.dataset_format = "jsonl"
    config.field_mappings.update(category="field")
    llm = Mock(side_effect=["J", "SCORE: 10"])
    monkeypatch.setattr(evaluation_manager, "analyze", llm)
    if entry == "cli":
        result = CliRunner().invoke(benchmark_group, ["run", "mmlu_pro", "--category", "science", "--limit", "1"])
        assert result.exit_code == 0, (result.output, result.exception)
    else:
        app = FastAPI()
        app.include_router(unified.benchmarks_router if entry == "unified" else legacy.router)
        app.dependency_overrides[unified.get_eval_request_user] = lambda: _USER
        app.dependency_overrides[unified.verify_api_key] = lambda: "7"
        app.dependency_overrides[unified.check_evaluation_rate_limit] = lambda: None
        with TestClient(app) as client:
            response = client.post(
                "/benchmarks/mmlu_pro/run", json={"limit": 1, "filter_categories": ["science"], "save_results": False}
            )
        assert response.status_code == 200, response.text
        assert response.json()["total_samples"] == 1
    candidate, judge = llm.call_args_list
    for text in (candidate.args[1], judge.args[2]):
        assert "Selected" in text and "Skip" not in text
        assert all(f"{chr(65 + i)}. option {i}" in text for i in range(10))
    assert "Compare with the correct answer: J" in judge.args[2]
    assert "correct answer: J" not in candidate.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 1, 2, 3])
async def test_samples_use_one_bounded_page_and_an_honest_total(registry, monkeypatch, count):
    calls = []

    def load(name, limit, **kwargs):
        calls.append((name, limit))
        return [{"id": i} for i in range(min(limit, count))]

    monkeypatch.setattr(loaders, "load_benchmark_dataset", load)
    page = await legacy.get_benchmark_samples("simpleqa", limit=2)
    assert calls == [("simpleqa", 3)]
    assert len(page.samples) == min(2, count)
    assert page.has_more is (count > 2)
    assert page.total_available == (None if count > 2 else count)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [unified, legacy])
async def test_cancelled_run_stops_reading_and_retains_worker_until_exit(endpoint, registry, monkeypatch):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    closed = threading.Event()
    consumed = []
    pool = BoundedDaemonPool(1)
    monkeypatch.setattr(loaders, "_LOADER_POOL", pool, raising=False)

    def dataset(*args, **kwargs):
        try:
            loop.call_soon_threadsafe(entered.set)
            release.wait(timeout=2)
            for i in range(100):
                consumed.append(i)
                yield {"question": "Q", "options": ["option"], "answer": "A"}
        finally:
            closed.set()

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=dataset))
    monkeypatch.setattr(evaluation_manager, "analyze", Mock(return_value="A"))
    request = endpoint.BenchmarkRunRequest(limit=2, filter_categories=["unmatched"], save_results=False)
    task = asyncio.create_task(endpoint.run_benchmark("mmlu_pro", request, current_user=_USER))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert pool.active_count == 1
    finally:
        release.set()
        async with asyncio.timeout(2):
            while pool.active_count:
                await asyncio.sleep(0.001)
    assert consumed == [0] and closed.is_set()


def test_qa_recipe_uses_declared_format_for_alternate_source(tmp_path):
    """A registry can refer to CSV exports whose filenames have another suffix."""
    registry = benchmark_registry.BenchmarkRegistry()
    registry.register(
        benchmark_registry.BenchmarkConfig.from_dict(
            {
                "name": "other_qa",
                "description": "test",
                "evaluation_type": "qa_evaluation",
                "dataset_source": str(tmp_path / "original.csv"),
                "dataset_format": "csv",
                "sampling": {"max_questions": 1},
            }
        )
    )
    export = tmp_path / "alternate.data"
    export.write_text("question;answer\nfirst;one\nsecond;two\n", encoding="utf-8")
    rows = loaders.load_benchmark_dataset("other_qa", source=str(export), registry=registry, delimiter=";", limit=1)
    assert rows == [{"question": "first", "answer": "one"}]


def test_ordered_qa_recipe_stops_after_filtered_prefix(registry, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import qa_recipe_runner

    path = tmp_path / "questions.jsonl"
    path.write_text('{"category":"other"}\n{"category":"science","question":"target"}\ninvalid tail')
    registry.register(
        benchmark_registry.BenchmarkConfig.from_dict(
            {
                "name": "my_qa",
                "evaluation_type": "qa_evaluation",
                "dataset_source": str(path),
                "description": "test",
                "dataset_format": "jsonl",
                "categories_to_test": ["science"],
                "sampling": {"max_questions": 1},
            }
        )
    )
    scorer = AsyncMock(return_value=[{"score": 1.0}])
    monkeypatch.setattr(qa_recipe_runner, "evaluate_questions", scorer)
    outcome = CliRunner().invoke(benchmark_group, ["run", "my_qa"])
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)
    assert scorer.await_args.args[1] == [{"category": "science", "question": "target"}]


def test_csv_converts_mapped_options_and_zero_based_answer(registry, tmp_path):
    path = tmp_path / "choices.csv"
    path.write_text('prompt,options,key\nchoose,"[""one"", ""two""]",0\n')
    config = registry.get("mmlu_pro")
    config.dataset_source = str(path)
    config.dataset_format = "csv"
    config.field_mappings.update(question="prompt", correct_answer="key")
    (row,) = loaders.load_benchmark_dataset(config.name)
    assert row["choices"] == ["one", "two"]
    assert row["correct_answer"] == "A"


@pytest.mark.parametrize("kind", ["csv", "jsonl"])
def test_remote_chunk_cleanup_on_early_close(kind, serve):
    first = b"a\n1\n" if kind == "csv" else b'{"a": "1"}\n'
    reads, closed = serve([first, b"unread"])
    stream = loaders.DatasetLoader.stream_large_file(_URL + "." + kind, kind, 1)
    assert next(stream) == [{"a": "1"}]
    stream.close()
    assert reads == [0]
    assert closed == [True]


def test_malformed_csv_closes_checked_response(serve):
    _, closed = serve([b"id,answer\n1,ok\n2,too many characters"])
    previous = csv.field_size_limit(8)
    try:
        with pytest.raises(csv.Error, match="field larger than field limit"):
            loaders.DatasetLoader.load_csv(_URL + ".csv")
    finally:
        csv.field_size_limit(previous)
    assert closed == [True]


@pytest.mark.parametrize("kind", ["json", "jsonl"])
def test_oversized_document_or_line_fails_closed(kind, monkeypatch, serve):
    monkeypatch.setattr(loaders, "_MAX_JSON_BYTES", 128)
    monkeypatch.setattr(loaders, "_MAX_LINE_CHARS", 128)
    _, closed = serve([b" " * 200, b"{}"])
    with pytest.raises(ValueError, match="exceeds"):
        loaders.load_benchmark_dataset("custom", source=_URL + "." + kind)
    assert closed == [True]


def test_response_reader_counts_bytes_in_writable_views() -> None:
    """A raw read reports bytes, including when the caller uses a wider element type."""
    reader = loaders._ResponseReader(iter([b"abcdEF"]), None)
    target = bytearray(4)
    assert reader.readinto(memoryview(target).cast("H")) == 4
    assert target == b"abcd"
    assert reader.readinto(target) == 2
    assert target[:2] == b"EF"
