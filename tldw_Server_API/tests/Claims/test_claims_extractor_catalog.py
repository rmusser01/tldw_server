import threading

import pytest

from tldw_Server_API.app.core.Claims_Extraction import extractor_registry
from tldw_Server_API.app.core.Claims_Extraction.extractor_catalog import (
    resolve_claims_extractor_mode,
    split_claims_sentences,
)


@pytest.mark.unit
def test_resolve_claims_extractor_mode_auto_detects_no_space_language():
    text = "这是一个比较长的中文句子。这里还有另一个比较长的句子。"
    mode, language = resolve_claims_extractor_mode("auto", text)
    assert mode == "heuristic"
    assert language == "zh"


@pytest.mark.unit
def test_split_claims_sentences_no_space_language():
    text = "这是一个比较长的中文句子。这里还有另一个比较长的句子。"
    sentences = split_claims_sentences(text, "zh")
    assert len(sentences) == 2
    assert all(sentence.endswith("。") for sentence in sentences)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_only_auto_and_detect_resolve_off_the_loop(monkeypatch):
    """Only automatic selection (which can load a local NLP pipeline) leaves the event loop thread."""
    original = extractor_registry.resolve_claims_strategy_mode
    threads: list[int] = []

    def recording_resolve(*args, **kwargs):
        threads.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(extractor_registry, "resolve_claims_strategy_mode", recording_resolve)
    strategy_map = {"heuristic": lambda *_: ["claim"], "llm": lambda *_: ["claim"]}
    text = "这是一个比较长的中文句子。这里还有另一个比较长的句子。"  # no-space language: auto never loads spaCy
    loop_thread = threading.get_ident()

    for mode in ("auto", "llm"):
        await extractor_registry.run_async_claims_strategy(
            requested_mode=mode, text=text, max_claims=1, strategy_map=strategy_map
        )

    assert threads[0] != loop_thread
    assert threads[1] == loop_thread
