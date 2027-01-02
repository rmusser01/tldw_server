"""Query expansion contracts shared by API requests, profiles, and rewrite providers."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import threading
from unittest.mock import AsyncMock, Mock, patch
from zipfile import BadZipFile, ZipFile

import pytest

from tldw_Server_API.app.core.RAG.rag_schemas_unified import UnifiedRAGRequest
from tldw_Server_API.app.core.RAG.rag_service import query_expansion, query_features
from tldw_Server_API.app.core.RAG.rag_service.advanced_config import ConfigManager
from tldw_Server_API.app.core.RAG.rag_service.profiles import get_profile_kwargs
from tldw_Server_API.app.core.RAG.rag_service.query_expansion import (
    SynonymExpansion,
    multi_strategy_expansion,
)
from tldw_Server_API.app.core.RAG.rag_service.query_features import QueryRewrite, QueryRewriter
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document


def _synset(*names):
    result = Mock()
    result.lemmas.return_value = [Mock(**{"name.return_value": name}) for name in names]
    return result


def _ordered_rewrites():
    query = "Model, MODEL modeler; model. Fast!"
    aliases = {"fast": ["quick", "swift", "speedy"], "model": ["network", "network", "system", "algorithm"]}
    expanded = asyncio.run(SynonymExpansion(aliases).expand(query))
    wordnet = Mock()
    wordnet.synsets.side_effect = lambda term: [_synset(*aliases.get(term, []))]
    with (
        patch.dict(vars(query_features), wordnet=wordnet),
        patch.object(query_features, "_has_wordnet", return_value=True),
    ):
        rewritten = QueryRewriter().rewrite_query(query, ["synonym"])
    assert all(isinstance(row, QueryRewrite) and row.rewrite_type == "synonym" for row in rewritten)
    return [expanded.variations, [row.rewritten_query for row in rewritten]]


@pytest.mark.unit
def test_bounded_synonyms_preserve_text_and_provider_order_across_hash_seeds():
    expected = [
        "Network, NETWORK modeler; network. Fast!",
        "System, SYSTEM modeler; system. Fast!",
        "Algorithm, ALGORITHM modeler; algorithm. Fast!",
        "Model, MODEL modeler; model. Quick!",
        "Model, MODEL modeler; model. Swift!",
    ]
    for seed in ("1", "314159"):
        result = subprocess.run(
            [sys.executable, "-m", "tldw_Server_API.tests.RAG_NEW.unit.test_query_expansion_contracts"],
            env={**os.environ, "PYTHONHASHSEED": seed, "DISABLE_NLTK_DOWNLOADS": "1"},
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert json.loads(result.stdout.splitlines()[-1]) == [expected, [*expected[:2], *expected[3:]]]


@pytest.mark.unit
def test_wordnet_rewriter_detects_the_standard_zipped_corpus(tmp_path, monkeypatch):
    import nltk

    corpora = tmp_path / "corpora"
    corpora.mkdir()
    with ZipFile(corpora / "wordnet.zip", "w") as archive:
        archive.writestr("wordnet/index.noun", "")
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path)])
    monkeypatch.setattr(query_features, "_ALLOW_NLTK_DOWNLOADS", False)
    query_features._has_wordnet.cache_clear()
    try:
        assert query_features._has_wordnet()
    finally:
        query_features._has_wordnet.cache_clear()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_corpus_alias_preserves_literal_replacement_and_punctuation(tmp_path, monkeypatch, rewrite_cache_path):
    (tmp_path / "Synonyms").mkdir()
    (tmp_path / "Synonyms" / "devices.json").write_text(
        json.dumps({"c++": [r"revision\1"], "neural net": ["graph"]}),
    )
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("TLDW_CONFIG_PATH", raising=False)
    query = "neural net, neural network; c++!"
    result = await multi_strategy_expansion(query, ["synonym"], corpus="devices")
    assert result == f"{query} graph, neural network; c++!"
    assert await _retrieve(query, ["synonym"], corpus="devices") == [query, result]
    query = "Use c++! ac++ and c++x."
    result = await multi_strategy_expansion(query, ["synonym"], corpus="devices")
    assert result == rf"{query} Use revision\1! ac++ and c++x."


@pytest.mark.unit
@pytest.mark.asyncio
async def test_synonym_expansion_retains_combined_form_after_substitutions():
    result = await SynonymExpansion({"model": ["network"]}).expand("Model, model!")
    assert result.variations == ["Network, network!", "(Model OR Network), (model OR network)!"]
    assert result.synonyms == {"model": ["network"]}


async def _retrieve(query, strategies, limit=1, corpus=None):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    request = UnifiedRAGRequest(
        query=query,
        sources=["media_db"],
        search_mode="fts",
        expand_query=True,
        expansion_strategies=strategies,
        max_query_variations=limit,
        corpus=corpus,
        enable_generation=False,
        enable_reranking=False,
        enable_cache=True,
    )
    retrieve = AsyncMock(
        return_value=[
            Document(id="1", content="record", metadata={}, source=DataSource.MEDIA_DB, score=0.8),
        ]
    )
    with patch.object(unified_pipeline, "MultiDatabaseRetriever") as factory:
        factory.return_value.retrieve = retrieve
        result = await unified_pipeline.unified_rag_pipeline(
            **request.model_dump(exclude_unset=True, exclude={"corpus"}),
            user_id="41",
        )
    calls = [call.kwargs["query"] for call in retrieve.await_args_list]
    assert result.metadata["retrieval_cache_hit"] is False
    assert "query_expansion" in result.metadata["cache_bypassed"]["modes"]
    assert result.expanded_queries == calls[1:]
    assert len(calls) <= 1 + limit
    return calls


@pytest.fixture
def rewrite_cache_path(tmp_path, monkeypatch):
    path = tmp_path / "rewrites.jsonl"
    monkeypatch.setenv("RAG_REWRITE_CACHE_PATH", str(path))
    return path


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strategies", "query", "variant"),
    [
        (None, "fast engine", "quick engine"),
        (["acronym"], "cpu load", "central processing unit load"),
        (["synonym"], "fast engine", "quick engine"),
        (["domain"], "chunking guide", "segmentation guide"),
        (["entity"], "archive 2024-03-29", "archive 2024-03-29 events"),
        (["entity"], "release v2.0", "release v2.0 changelog"),
        (get_profile_kwargs("production")["expansion_strategies"], "fast engine", "quick engine"),
        (get_profile_kwargs("research")["expansion_strategies"], "archive 2024-03-29", "archive 2024-03-29 events"),
    ],
)
async def test_admitted_strategies_reach_backend(strategies, query, variant, rewrite_cache_path):
    assert await _retrieve(query, strategies) == [query, f"{query} {variant}"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_production_profile_keeps_general_rewrites_when_dictionary_has_no_match(rewrite_cache_path):
    strategies = get_profile_kwargs("production")["expansion_strategies"]
    assert await _retrieve("terrier traits", strategies) == ["terrier traits", "What about terrier traits?"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("strategies", [["semantic"], ConfigManager().get_config()["query"]["expansion_strategies"]])
async def test_semantic_uses_first_broader_wordnet_concept(strategies, rewrite_cache_path, monkeypatch):
    synset = _synset("terrier")
    synset.hypernyms.return_value = [_synset("hunting_dog")]
    wordnet = Mock()
    wordnet.synsets.side_effect = lambda term: [synset] if term == "terrier" else []
    monkeypatch.setitem(vars(query_features), "wordnet", wordnet)
    query = "terrier traits"
    assert await _retrieve(query, strategies) == [query, f"{query} {query} (hunting dog)"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("strategies", [["semantic"], ConfigManager().get_config()["query"]["expansion_strategies"]])
async def test_semantic_is_local_off_loop_and_ignores_stale_concepts(strategies, rewrite_cache_path, monkeypatch):
    import nltk

    from tldw_Server_API.app.core.RAG.rag_service.rewrite_cache import RewriteCache

    query = "terrier traits"
    intent = query_features.QueryAnalyzer().analyze_query(query).intent.value
    cache = RewriteCache(path=str(rewrite_cache_path))
    stale = f"{query} {query} (stale concept)"
    cache.put(query, [stale], strategies=strategies, intent=intent)
    assert cache.get(query, strategies=strategies, intent=intent) == [stale]

    monkeypatch.setattr(nltk.data, "path", [])
    monkeypatch.setattr(query_features, "_ALLOW_NLTK_DOWNLOADS", True)
    download = Mock(side_effect=AssertionError("search requested an NLTK download"))
    monkeypatch.setattr(query_features, "_download_with_timeout", download)
    for cached in (query_features._has_stopwords, query_features._has_punkt):
        cached.cache_clear()
    wordnet = Mock()
    event_loop_thread = threading.get_ident()
    synset = _synset("terrier")
    synset.hypernyms.return_value = [_synset("hunting_dog")]
    lookups = []

    def local_synsets(term):
        lookups.append(threading.get_ident())
        return [synset] if term == "terrier" else []

    wordnet.synsets.side_effect = local_synsets
    monkeypatch.setitem(vars(query_features), "wordnet", wordnet)
    assert await _retrieve(query, strategies) == [query, f"{query} {query} (hunting dog)"]
    assert lookups and event_loop_thread not in lookups
    wordnet.synsets.side_effect = LookupError("missing corpus")
    assert await _retrieve(query, strategies) == [query]
    download.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_switching_explicit_strategies_ignores_warm_rewrites(rewrite_cache_path, monkeypatch):
    query = "fast 2024-03-29"
    assert await _retrieve(query, None) == [query, f"{query} quick 2024-03-29"]
    from tldw_Server_API.app.core.RAG.rag_service.rewrite_cache import RewriteCache

    assert RewriteCache(user_id="41").db_path.stat().st_size > 0
    assert await _retrieve(query, ["entity"]) == [query, f"{query} {query} events"]
    calls = await _retrieve(query, ["entity"], limit=3)
    assert calls == [query, f"{query} {query} events"]
    wordnet = Mock()
    wordnet.synsets.side_effect = LookupError("no installed WordNet corpus")
    monkeypatch.setitem(vars(query_features), "wordnet", wordnet)
    assert await _retrieve(query, ["semantic"]) == [query]
    assert await _retrieve(query, ["entity"], limit=0) == [query]


@pytest.mark.unit
def test_rewrite_cache_scopes_strategy_corpus_and_exact_text(rewrite_cache_path):
    from tldw_Server_API.app.core.RAG.rag_service.rewrite_cache import RewriteCache

    cache = RewriteCache(path=str(rewrite_cache_path))
    cache.put("Model!", ["Network!"], corpus="hardware", strategies=["synonym"])
    reopened = RewriteCache(path=str(rewrite_cache_path))
    assert reopened.get("Model!", corpus="hardware", strategies=["synonym"]) == ["Network!"]
    assert reopened.get("Model!", corpus="hardware", strategies=["entity"]) is None
    assert reopened.get("Model!", corpus="biology", strategies=["synonym"]) is None
    assert reopened.get("model", corpus="hardware", strategies=["synonym"]) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_entity_failure_falls_through_to_semantic_and_bad_zip_keeps_query_searchable(
    rewrite_cache_path,
    monkeypatch,
):
    async def _broken_entity(_query: str) -> list[str]:
        raise RuntimeError("entity extractor unavailable")

    synset = _synset("terrier")
    synset.hypernyms.return_value = [_synset("hunting_dog")]
    wordnet = Mock()
    wordnet.synsets.side_effect = lambda term: [synset] if term == "terrier" else []

    monkeypatch.setattr(query_expansion, "entity_recognition_expansion", _broken_entity)
    monkeypatch.setitem(vars(query_features), "wordnet", wordnet)

    query = "terrier traits"
    assert await multi_strategy_expansion(query, ["entity", "semantic"]) == f"{query} {query} (hunting dog)"

    wordnet.synsets.side_effect = BadZipFile("corrupt wordnet archive")
    assert await multi_strategy_expansion(query, ["entity", "semantic"]) == query
    assert await _retrieve(query, ["semantic"]) == [query]


@pytest.mark.unit
def test_lazy_nltk_corpus_loader_serializes_concurrent_cold_start():
    load_calls = 0

    class _LoadedCorpus:
        def ensure_loaded(self):
            nonlocal load_calls
            load_calls += 1

    class LazyCorpusLoader:
        def ensure_loaded(self):
            nonlocal load_calls
            load_calls += 1
            self.__class__ = _LoadedCorpus

    proxy = LazyCorpusLoader()
    barrier = threading.Barrier(8)

    def _worker():
        barrier.wait(timeout=5)
        return query_features._ensure_nltk_corpus_loaded(proxy)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [future.result(timeout=5) for future in [pool.submit(_worker) for _ in range(8)]]

    assert all(item is proxy for item in results)
    assert type(proxy) is _LoadedCorpus
    assert load_calls == 1
    assert query_features._ensure_nltk_corpus_loaded(proxy) is proxy
    assert load_calls == 1

    mock_corpus = Mock()
    assert query_features._ensure_nltk_corpus_loaded(mock_corpus) is mock_corpus
    mock_corpus.ensure_loaded.assert_not_called()


if __name__ == "__main__":
    print(json.dumps(_ordered_rewrites()))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_query_expansion_runs_all_rewrite_cache_io_off_loop(monkeypatch, rewrite_cache_path):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    calls = []
    event_loop = threading.get_ident()

    class Cache:
        def __init__(self, *, user_id):
            calls.append(("open", threading.get_ident(), str(user_id)))

        def get(self, *args, **kwargs):
            calls.append(("get", threading.get_ident(), None))
            return ["cached"]

        def put(self, *args, **kwargs):
            calls.append(("put", threading.get_ident(), None))

    monkeypatch.setattr(unified_pipeline, "RewriteCache", Cache)
    assert "cached" in await _retrieve("fast", ["synonym"], limit=4)
    assert [call[0] for call in calls] == ["open", "get", "put"]
    assert calls[0][2] == "41"
    assert all(thread != event_loop for _, thread, _ in calls)
