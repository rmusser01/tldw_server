"""Public rerank requests and process-local models have independent lifetimes."""

import asyncio
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import llamacpp
from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking as ar
from tldw_Server_API.app.core.RAG.rag_service.types import Document


class Probe:
    """Hold a real worker at initialization or inference while the ASGI loop remains available."""

    def __init__(self):
        self.lock = threading.Lock()
        self.loads = Counter()
        self.calls = []
        self.active = Counter()
        self.max_active = Counter()
        self.loop_calls = []
        self.loop_thread = threading.get_ident()
        self.stage = None
        self.entered = threading.Event()
        self.release = threading.Event()
        self.duplicate = threading.Event()
        self.fail_load = False
        self.loading = 0
        self.max_loading = 0
        self.full = threading.Event()
        self.overflow = threading.Event()
        self.overlap = threading.Event()

    def pause(self, stage):
        if threading.get_ident() == self.loop_thread:
            self.loop_calls.append(stage)
        if self.stage == stage:
            self.entered.set()
            # An inline baseline call must fail the test without deadlocking the request loop.
            if threading.get_ident() != self.loop_thread and not self.release.wait(5):
                raise TimeoutError("test worker was not released")

    def load(self, name):
        with self.lock:
            self.loads[name] += 1
            if self.loads[name] > 1:
                self.duplicate.set()
            self.loading += 1
            self.max_loading = max(self.max_loading, self.loading)
            if self.loading >= 4:
                self.full.set()
            if self.loading > 4:
                self.overflow.set()
        try:
            self.pause("load")
            if self.fail_load:
                raise RuntimeError("local load failed")
        finally:
            with self.lock:
                self.loading -= 1

    def score(self, name, query, count):
        with self.lock:
            self.calls.append((name, query))
            self.active[name] += 1
            self.max_active[name] = max(self.max_active[name], self.active[name])
            if self.active[name] > 1:
                self.overlap.set()
        try:
            self.pause("score")
            if query == "fail":
                raise ValueError("local inference failed")
            return [index / max(1, count - 1) for index in range(count)]
        finally:
            with self.lock:
                self.active[name] -= 1


@pytest.fixture
def probe(monkeypatch, tmp_path):
    observed = Probe()

    class Ranker:
        def __init__(self, model_name, cache_dir):
            self.name = model_name
            observed.load(model_name)

        def rerank(self, request):
            scores = observed.score(self.name, request.query, len(request.passages))
            return [dict(passage, score=score) for passage, score in reversed(list(zip(request.passages, scores)))]

    class CrossEncoder:
        def __init__(self, name, **kwargs):
            self.name = name
            observed.load(name)

        def predict(self, pairs, **kwargs):
            return observed.score(self.name, pairs[0][0], len(pairs))

    monkeypatch.setenv("RAG_FLASHRANK_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_FLASHRANK_MODEL_NAME", "local-test")
    monkeypatch.setenv("RAG_TRANSFORMERS_RERANKER_MODEL", "local/test")
    monkeypatch.setitem(sys.modules, "flashrank", SimpleNamespace(Ranker=Ranker, RerankRequest=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=CrossEncoder))
    return observed


@pytest.fixture
async def client():
    app = FastAPI()
    app.include_router(llamacpp.public_router)
    app.dependency_overrides[llamacpp.get_request_user] = lambda: object()
    app.dependency_overrides[llamacpp.check_rate_limit] = lambda: None

    @app.get("/ready")
    async def ready():
        return {"ready": True}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as session:
        yield session


def _post(client, alias, backend, query="good", top_n=2):
    model = "local-test" if backend == "auto" else "local/test"
    return client.post(
        alias,
        json={"backend": backend, "model": model, "query": query, "documents": ["one", "two", "two"], "top_n": top_n},
    )


def _indices(response):
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    return [item["index"] for item in response.json()["results"]]


@pytest.mark.parametrize("backend", ["auto", "transformers"])
@pytest.mark.parametrize("stage", ["load", "score"])
async def test_slow_models_leave_both_aliases_responsive_and_keep_per_request_top_n(client, probe, backend, stage):
    probe.stage = stage
    first = asyncio.create_task(_post(client, "/v1/reranking", backend, top_n=1))
    try:
        assert await asyncio.to_thread(probe.entered.wait, 5)  # nosec B101 - pytest assertion
        second = asyncio.create_task(_post(client, "/v1/rerank", backend, top_n=3))
        health = await client.get("/ready")
        await asyncio.to_thread(probe.duplicate.wait, 0.10)
        busy = not first.done()
    finally:
        probe.release.set()
    results = await asyncio.gather(first, second)
    assert health.json() == {"ready": True} and busy  # nosec B101 - pytest assertion
    assert probe.loop_calls == []  # nosec B101 - pytest assertion
    assert [_indices(item) for item in results] == [[2], [2, 1, 0]]  # nosec B101 - pytest assertion
    assert _indices(await _post(client, "/v1/reranking", backend)) == [2, 1]  # nosec B101
    assert list(probe.loads.values()) == [1]  # nosec B101 - pytest assertion
    assert set(probe.max_active.values()) == {1}  # nosec B101 - pytest assertion


@pytest.mark.parametrize("backend", ["auto", "transformers"])
@pytest.mark.parametrize("stage", ["load", "score"])
async def test_cancelling_one_alias_leaves_shared_work_safe_for_the_other(client, probe, backend, stage):
    probe.stage = stage
    first = asyncio.create_task(_post(client, "/v1/rerank", backend, query="cancel"))
    try:
        assert await asyncio.to_thread(probe.entered.wait, 5)  # nosec B101 - pytest assertion
        first.cancel()
        second = asyncio.create_task(_post(client, "/v1/reranking", backend, query="survivor", top_n=1))
        await asyncio.to_thread(probe.duplicate.wait, 0.10)
    finally:
        probe.release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert _indices(await second) == [2]  # nosec B101 - pytest assertion
    assert list(probe.loads.values()) == [1]  # nosec B101 - pytest assertion
    assert max(probe.max_active.values()) == 1  # nosec B101 - pytest assertion


@pytest.mark.parametrize("fail", [False, True])
def test_concurrent_sync_factories_share_one_result_or_failure_then_retry(probe, fail):
    probe.stage = "load"
    probe.fail_load = fail
    callers = 6
    start = threading.Barrier(callers + 1)

    def construct():
        start.wait(5)
        return ar.create_reranker(ar.RerankingStrategy.FLASHRANK)

    with ThreadPoolExecutor(max_workers=callers) as workers:
        requests = [workers.submit(construct) for _ in range(callers)]
        start.wait(5)
        try:
            assert probe.entered.wait(5)  # nosec B101 - pytest assertion
            probe.duplicate.wait(0.15)
        finally:
            probe.release.set()
        models = [request.result(5)._ranker for request in requests]
    assert probe.loads["local-test"] == 1  # nosec B101 - pytest assertion
    assert len({id(model) for model in models}) == 1  # nosec B101 - pytest assertion
    assert (models[0] is None) == fail  # nosec B101 - pytest assertion
    probe.fail_load = False
    assert ar.create_reranker(ar.RerankingStrategy.FLASHRANK)._ranker is not None  # nosec B101
    assert probe.loads["local-test"] == (2 if fail else 1)  # nosec B101 - pytest assertion


def test_lru_evicts_idle_least_recent_model_and_preserves_model_keys(probe):
    for name in ["a", "b", "c", "d", "a", "e", "b"]:
        ar.create_reranker(ar.RerankingStrategy.FLASHRANK, ar.RerankingConfig(model_name=name))
    assert probe.loads == {"a": 1, "b": 2, "c": 1, "d": 1, "e": 1}  # nosec B101 - pytest assertion


@pytest.mark.parametrize("backend", ["auto", "transformers"])
async def test_inference_failure_preserves_existing_fallback_and_warmed_model(client, probe, backend):
    assert _indices(await _post(client, "/v1/rerank", backend, query="fail")) == [0, 1]  # nosec B101
    assert _indices(await _post(client, "/v1/reranking", backend, query="retry")) == [2, 1]  # nosec B101
    assert list(probe.loads.values()) == [1]  # nosec B101 - pytest assertion
    assert probe.loop_calls == []  # nosec B101 - pytest assertion


@pytest.mark.parametrize("strategy", [ar.RerankingStrategy.FLASHRANK, ar.RerankingStrategy.CROSS_ENCODER])
async def test_direct_async_engine_scoring_is_offloop_for_distinct_models(probe, strategy):
    def create(name):
        return ar.create_reranker(strategy, ar.RerankingConfig(model_name=name))

    left, right = await asyncio.gather(asyncio.to_thread(create, "left"), asyncio.to_thread(create, "right"))
    docs = [Document(id="0", content="document", metadata={})]
    probe.stage = "score"
    a = asyncio.create_task(left.rerank("left query", docs))
    try:
        assert await asyncio.to_thread(probe.entered.wait, 5)  # nosec B101 - pytest assertion
        b = asyncio.create_task(right.rerank("right query", docs))
        for _ in range(100):
            with probe.lock:
                if sum(probe.active.values()) == 2:
                    break
            await asyncio.sleep(0.005)
        with probe.lock:
            overlapping = sum(probe.active.values())
    finally:
        probe.release.set()
    await asyncio.gather(a, b)
    assert overlapping == 2  # nosec B101 - pytest assertion
    assert probe.loop_calls == []  # nosec B101 - pytest assertion


def test_distinct_cold_loads_are_parallel_and_bounded_before_completion(probe):
    callers = 8
    start = threading.Barrier(callers + 1)
    probe.stage = "load"

    def construct(index):
        start.wait(5)
        return ar.create_reranker(ar.RerankingStrategy.FLASHRANK, ar.RerankingConfig(model_name=str(index)))

    with ThreadPoolExecutor(max_workers=callers) as workers:
        requests = [workers.submit(construct, index) for index in range(callers)]
        start.wait(5)
        try:
            assert probe.full.wait(5)  # nosec B101 - pytest assertion
            probe.overflow.wait(0.15)
        finally:
            probe.release.set()
        assert all(request.result(5)._ranker is not None for request in requests)  # nosec B101
    assert probe.max_loading == 4  # nosec B101 - pytest assertion
    assert len(probe.loads) == callers  # nosec B101 - pytest assertion


@pytest.mark.parametrize("alias", ["/v1/rerank", "/v1/reranking"])
async def test_sync_backend_callable_uses_worker_and_preserves_async_results(client, probe, alias, monkeypatch):
    class SyncAdapter:
        def rerank(self, query, docs):
            probe.pause("adapter")

            async def results():
                return [SimpleNamespace(document=docs[1], rerank_score=0.6)]

            return results()

    monkeypatch.setattr(ar, "create_reranker", lambda *_args: SyncAdapter())
    assert _indices(await _post(client, alias, "auto")) == [1]  # nosec B101 - pytest assertion
    assert probe.loop_calls == []  # nosec B101 - pytest assertion


def test_queued_scores_for_one_model_leave_shared_executor_available(probe, monkeypatch):
    """A busy model must not occupy extra workers needed by unrelated async requests."""
    left = ar.create_reranker(ar.RerankingStrategy.FLASHRANK)
    right = ar.create_reranker(ar.RerankingStrategy.FLASHRANK, ar.RerankingConfig(model_name="other"))
    docs = [Document(id="0", content="document", metadata={})]
    ready = threading.Event()
    original = probe.score

    def score(model, query, count):
        if model == "other":
            ready.set()
            return [0.5] * count
        return original(model, query, count)

    monkeypatch.setattr(probe, "score", score)

    async def exercise():
        # A dedicated event loop makes this small shared pool local to this test.
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        probe.stage = "score"
        pending = [asyncio.create_task(left.rerank(str(index), docs)) for index in range(4)]
        try:
            for _ in range(100):
                if probe.entered.is_set():
                    break
                await asyncio.sleep(0.005)
            other = asyncio.create_task(right.rerank("independent", docs))
            for _ in range(100):
                if ready.is_set():
                    break
                await asyncio.sleep(0.005)
            before_release = ready.is_set()
            # A queued request can be cancelled without invoking its scorer.
            pending[-1].cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending.pop()
        finally:
            probe.release.set()
        await asyncio.gather(*pending, other)
        assert before_release  # nosec B101 - pytest assertion
        assert ("local-test", "3") not in probe.calls  # nosec B101 - pytest assertion

    asyncio.run(exercise())


def test_clearing_during_a_load_does_not_restore_its_old_generation(probe, monkeypatch):
    entered = [threading.Event(), threading.Event()]
    releases = [threading.Event(), threading.Event()]
    calls = iter(range(2))

    def controlled_load(_name):
        index = next(calls)
        entered[index].set()
        if not releases[index].wait(5):
            raise TimeoutError("load was not released")

    monkeypatch.setattr(probe, "load", controlled_load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(ar.create_reranker, ar.RerankingStrategy.FLASHRANK)
        try:
            assert entered[0].wait(5)  # nosec B101
            ar.clear_reranker_model_cache()
            newer = pool.submit(ar.create_reranker, ar.RerankingStrategy.FLASHRANK)
            assert entered[1].wait(5)  # nosec B101
            # The outdated load finishes between clear() and the new generation's completion.
            releases[0].set()
            old_model = old.result(5)._ranker
        finally:
            for release in releases:
                release.set()
        new_model = newer.result(5)._ranker
    retained = ar.create_reranker(ar.RerankingStrategy.FLASHRANK)
    assert old_model is not new_model and retained._ranker is new_model  # nosec B101


@pytest.mark.parametrize("strategy", ["flashrank", "cross_encoder"])
async def test_offline_preinstalled_models_match_both_public_aliases(client, monkeypatch, tmp_path, strategy, request):
    import os
    from pathlib import Path

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    # Other suites install process-wide ML stubs at collection. Exercise the
    # installed classifier in a fresh interpreter when this process has a stub.
    if strategy == "cross_encoder" and any(
        name in sys.modules and not getattr(sys.modules[name], "__file__", None)
        for name in ("transformers", "torch", "sentence_transformers")
    ):
        import subprocess  # nosec B404 - isolated native test interpreter

        from defusedxml import ElementTree

        if os.environ.get("TLDW_TEST_ISOLATED_RERANK_MODEL"):
            pytest.fail("The isolated classifier test still has a stubbed ML dependency")
        report = tmp_path / "native-result.xml"
        result = await asyncio.to_thread(
            subprocess.run,  # nosec B603 - run this exact pytest node without a shell
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}", request.node.nodeid],
            cwd=request.config.rootpath,
            env={**os.environ, "TLDW_TEST_ISOLATED_RERANK_MODEL": "1"},
            capture_output=True, text=True, timeout=120, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr  # nosec B101
        (case,) = ElementTree.parse(report).iter("testcase")
        if (skipped := case.find("skipped")) is not None:
            pytest.skip(skipped.get("message", "Optional native model dependency is unavailable"))
        return
    fields = {}
    if strategy == "flashrank":
        pytest.importorskip("flashrank")
        model = "ms-marco-TinyBERT-L-2-v2"
        cache_dir = Path(ar._resolve_flashrank_cache_dir(os.getenv("RAG_FLASHRANK_CACHE_DIR")))
        if not (cache_dir / model / "flashrank-TinyBERT-L-2-v2.onnx").is_file():
            pytest.skip("Install the optional local FlashRank ONNX fixture to run native inference")
        monkeypatch.setenv("RAG_FLASHRANK_MODEL_NAME", model)
        monkeypatch.setenv("RAG_FLASHRANK_CACHE_DIR", str(cache_dir))
    else:
        transformers = pytest.importorskip("transformers")
        tokenizers = pytest.importorskip("tokenizers")
        torch = pytest.importorskip("torch")
        pytest.importorskip("sentence_transformers")
        # Exercise a real tokenizer, classifier, and native inference without downloading weights.
        pad, unk, cls, sep = "[PAD]", "[UNK]", "[CLS]", "[SEP]"
        vocab = {word: i for i, word in enumerate([pad, unk, cls, sep, "[MASK]", "bear", "panda", "tree"])}
        tokenizer = tokenizers.Tokenizer(tokenizers.models.WordPiece(vocab, unk_token=unk))
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.BertPreTokenizer()
        transformers.PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token=pad, unk_token=unk, cls_token=cls, sep_token=sep
        ).save_pretrained(tmp_path)
        config = transformers.BertConfig(
            vocab_size=len(vocab),
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            num_labels=1,
            max_position_embeddings=64,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            transformers.BertForSequenceClassification(config).save_pretrained(tmp_path)
        monkeypatch.setenv("RAG_TRANSFORMERS_RERANKER_MODEL", str(tmp_path))
        fields = {"backend": "transformers", "model": str(tmp_path)}

    query, texts = "panda bear", ["panda bear", "tree", "panda"]
    docs = [Document(id=str(i), content=text, metadata={}) for i, text in enumerate(texts)]
    strict = await asyncio.to_thread(ar.create_preinstalled_local_reranker, strategy, top_k=2)
    expected = await strict.rerank(query, docs)
    assert len(expected) == 2 and any(row.rerank_score > 0 for row in expected)  # nosec B101
    for alias, top_n in [("/v1/rerank", 1), ("/v1/reranking", 2)]:
        response = await client.post(alias, json={"query": query, "documents": texts, "top_n": top_n, **fields})
        assert _indices(response) == [int(row.document.id) for row in expected[:top_n]]  # nosec B101
        actual = [row["score"] for row in response.json()["results"]]
        assert actual == pytest.approx([row.rerank_score for row in expected[:top_n]])  # nosec B101


@pytest.mark.parametrize("release_model", ["clear", "evict"])
async def test_cached_worker_and_cancelled_payload_lifetimes(probe, monkeypatch, release_model):
    import gc
    import weakref

    threads = []
    original = probe.score

    def score(name, query, count):
        threads.append(threading.current_thread())
        return original(name, query, count)

    monkeypatch.setattr(probe, "score", score)
    engine = await asyncio.to_thread(ar.create_reranker, ar.RerankingStrategy.FLASHRANK)
    weights = weakref.ref(engine._ranker)
    docs = [Document(id="0", content="running", metadata={})]
    probe.stage = "score"
    running = asyncio.create_task(engine.rerank("running", docs))
    try:
        assert await asyncio.to_thread(probe.entered.wait, 5)  # nosec B101
        queued_doc = Document(id="1", content="queued", metadata={})
        payload = weakref.ref(queued_doc)
        queued = asyncio.create_task(engine.rerank("cancel this", [queued_doc]))
        del queued_doc
        await asyncio.sleep(0)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        del queued
        await asyncio.sleep(0)
        gc.collect()
        payload_released = payload() is None
        if release_model == "clear":
            ar.clear_reranker_model_cache()
        else:
            for name in ["b", "c", "d", "e"]:
                await asyncio.to_thread(
                    ar.create_reranker, ar.RerankingStrategy.FLASHRANK, ar.RerankingConfig(model_name=name)
                )
    finally:
        probe.release.set()
    await running
    # An already-held engine remains usable after its cache entry is gone.
    await engine.rerank("held", docs)
    del engine, running
    await asyncio.sleep(0)
    gc.collect()
    await asyncio.to_thread(threads[0].join, 2)
    assert payload_released  # nosec B101 - even while native inference was blocked
    assert weights() is None and not threads[0].is_alive()  # nosec B101
    assert [query for _, query in probe.calls] == ["running", "held"]  # nosec B101


def test_independent_loops_share_the_same_native_model(probe):
    docs = [Document(id="0", content="text", metadata={})]
    start = threading.Barrier(3)
    probe.stage = "score"

    def score(query):
        engine = ar.create_reranker(ar.RerankingStrategy.FLASHRANK)
        start.wait(3)
        return asyncio.run(engine.rerank(query, docs))

    with ThreadPoolExecutor(max_workers=2) as callers:
        first, second = (callers.submit(score, query) for query in ["one", "two"])
        start.wait(3)
        try:
            assert probe.entered.wait(3)  # nosec B101
            only_one_active = not probe.overlap.wait(0.1)
        finally:
            probe.release.set()
        assert len(first.result(3)) == len(second.result(3)) == 1  # nosec B101
    assert only_one_active and probe.max_active["local-test"] == 1  # nosec B101
    assert probe.loads["local-test"] == 1  # nosec B101


def test_failed_load_leaves_no_scoring_worker(probe, monkeypatch):
    started = []
    original = threading.Thread.start

    def record(thread, *args, **kwargs):
        started.append(thread.name)
        return original(thread, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", record)
    probe.fail_load = True
    failed = ar.create_reranker(ar.RerankingStrategy.FLASHRANK)
    probe.fail_load = False
    retry = ar.create_reranker(ar.RerankingStrategy.FLASHRANK)
    assert failed._ranker is None and retry._ranker is not None  # nosec B101
    assert started == []  # nosec B101 - worker starts only on first use of a successful load


async def test_qwen_specialization_loads_once_and_scores_offloop(client, probe, monkeypatch):
    class Tokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            probe.pause("tokenizer")
            return cls()

        def convert_tokens_to_ids(self, token):
            probe.pause("prompt tokens")
            return {"no": 0, "yes": 1}[token]

        def encode(self, text, **kwargs):
            return [0]

    class Model:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            probe.load(name)
            return cls()

        def eval(self):
            return self

    model_name = "Qwen/Qwen3-Reranker-0.6B"
    monkeypatch.setenv("RAG_TRANSFORMERS_RERANKER_MODEL", model_name)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Tokenizer, AutoModelForCausalLM=Model)
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(ar, "load_prompt", lambda *_: None)
    monkeypatch.setattr(ar.Qwen3CausalLMReranker, "_process_inputs", lambda self, pairs: pairs)
    monkeypatch.setattr(
        ar.Qwen3CausalLMReranker, "_compute_logits", lambda self, pairs: probe.score(model_name, "qwen", len(pairs))
    )
    request = {"backend": "transformers", "query": "qwen", "documents": ["one", "two"], "model": model_name}
    first, second = await asyncio.gather(
        client.post("/v1/rerank", json={**request, "top_n": 1}),
        client.post("/v1/reranking", json={**request, "top_n": 2}),
    )
    assert [_indices(first), _indices(second)] == [[1], [1, 0]]  # nosec B101
    assert probe.loads[model_name] == 1 and probe.loop_calls == []  # nosec B101
