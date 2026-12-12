"""Work limits for transcript expansion, embedding calls and split selection."""

import asyncio
from collections import UserDict
from threading import Event

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Transcript_TreeSegmentation import (
    DEFAULT_CONFIGS,
    SegNode,
    TreeSegmenter,
)
from tldw_Server_API.tests.Audio.test_audio_transcriptions_hotwords import (
    TEST_API_KEY,
    _make_wav_bytes,
    _setup_stubbed_audio_app,
)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "width", "size", "reason"),
    [
        (4097, 0, 1, "entries"),
        (2, 33, 1, "width"),
        (501, 0, 1000, "source"),
        (402, 4, 1000, "expanded"),
        (2, 1, 16000, "block"),
    ],
)
async def test_rejects_excess_work_before_building_any_block_or_embedding(count, width, size, reason):
    copied, sent = [], []

    class Entry(UserDict):
        def __iter__(self):
            copied.append(True)
            return super().__iter__()

    async def record(chunks):
        sent.append(len(chunks))
        return [[1.0]] * len(chunks)

    entries = [Entry(composite="x" * size)] * count
    with pytest.raises(ValueError, match=reason):
        await TreeSegmenter.create_async({"UTTERANCE_EXPANSION_WIDTH": width}, entries, record)
    assert (copied, sent) == ([], [])


@pytest.mark.unit
@given(st.lists(st.text(max_size=20), min_size=1, max_size=40), st.integers(0, 32))
def test_contexts_include_only_the_requested_lines(texts, width):
    entries = [{"composite": text, "convo": "untrusted metadata"} for text in texts]
    tree = TreeSegmenter({"UTTERANCE_EXPANSION_WIDTH": width}, entries, auto_embed=False)
    expected = ["\n".join(texts[max(0, i - width) : i + 1]) for i in range(len(entries))]
    assert [block["convo"] for block in tree.blocks] == expected


@pytest.mark.unit
@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(("count", "size"), [(201, 1), (15, 32000)])
def test_every_call_respects_entry_and_character_limits(use_async, count, size):
    calls = []

    async def record(chunks):
        calls.append(chunks)
        return [[1.0]] * len(chunks)

    configs = {"EMBEDDING_BATCH_SIZE": 10000, "UTTERANCE_EXPANSION_WIDTH": 0}
    entries = [{"composite": str(i % 10) * size} for i in range(count)]
    if use_async:
        asyncio.run(TreeSegmenter.create_async(configs, entries, record))
    else:
        TreeSegmenter(configs, entries, record)
    assert all(len(call) <= 100 and sum(map(len, call)) <= 256000 for call in calls)
    assert [text for call in calls for text in call] == [e["composite"] for e in entries]


@pytest.mark.unit
@pytest.mark.parametrize("count", [10, 101, 1024])
def test_split_only_copies_winning_children_and_preserves_earliest_tie(count):
    copied = []

    class Entries(list):
        def __getitem__(self, key):
            result = super().__getitem__(key)
            if isinstance(key, slice):
                copied.append(len(result))
            return result

    entries = Entries({"index": i, "embedding": [1.0, 0.0]} for i in range(count))
    node = SegNode("*", entries, DEFAULT_CONFIGS)
    half = count // 2
    assert node.split_negative_log_likelihood == pytest.approx(0.01 * (half**2 + (count - half) ** 2))
    assert copied == [half, count - half]


@pytest.fixture
def segmentation_client(monkeypatch, bypass_api_limits):
    """Mount the audio routes with a local transcriber and recording embedder."""
    app, _ = _setup_stubbed_audio_app(monkeypatch)
    adapter_type = type(stt_provider_adapter.get_stt_provider_registry().get_adapter("vibevoice"))
    original = adapter_type.transcribe_batch
    lines, calls = [], []

    def transcribe(*args, **kwargs):
        return {**original(*args, **kwargs), "text": "\n".join(lines)}

    async def embed(_self, chunks):
        calls.extend(chunks)
        return [[1.0]] * len(chunks)

    monkeypatch.setattr(adapter_type, "transcribe_batch", transcribe)
    monkeypatch.setattr(TreeSegmenter, "_default_embedder", embed)
    with bypass_api_limits(app), TestClient(app, headers={"X-API-KEY": TEST_API_KEY}) as client:
        yield client, lines, calls


def _submit(client, lines, direct):
    if direct:
        return client.post("/api/v1/audio/segment/transcript", json={"entries": [{"composite": x} for x in lines]})
    return client.post(
        "/api/v1/audio/transcriptions",
        files={"file": ("sample.wav", _make_wav_bytes(), "audio/wav")},
        data={"model": "vibevoice-asr", "response_format": "json", "segment": "true"},
    )


@pytest.mark.integration
def test_both_routes_keep_ordered_contexts_and_identical_boundaries(segmentation_client):
    client, lines, calls = segmentation_client
    lines.extend(f"line {i}" for i in range(12))
    expected = ["\n".join(lines[max(0, i - 2) : i + 1]) for i in range(12)]
    direct = _submit(client, lines, True)
    auto = _submit(client, lines, False)
    assert direct.status_code == auto.status_code == 200
    assert calls == expected * 2
    assert direct.json() == auto.json()["segmentation"]


@pytest.mark.integration
def test_oversized_transcript_is_rejected_or_left_unsegmented(segmentation_client):
    client, lines, calls = segmentation_client
    lines.extend(["x" * 16000, "y" * 16000])
    direct = _submit(client, lines, True)
    auto = _submit(client, lines, False)
    assert direct.status_code == 422
    assert auto.status_code == 200
    assert auto.json()["text"] == "\n".join(lines)
    assert "segmentation" not in auto.json()
    assert not calls


@pytest.mark.integration
@pytest.mark.parametrize("direct", [True, False])
def test_heartbeat_runs_while_selecting_splits(segmentation_client, monkeypatch, direct):
    client, lines, _ = segmentation_client
    lines.extend(["hello"] * 1024)
    original = TreeSegmenter.segment_meeting
    loop = client.portal.call(asyncio.get_running_loop)
    beats = []

    def split(self, K):
        heartbeat = Event()
        loop.call_soon_threadsafe(heartbeat.set)
        beats.append(heartbeat.wait(timeout=2))
        return original(self, K)

    monkeypatch.setattr(TreeSegmenter, "segment_meeting", split)
    assert _submit(client, lines, direct).status_code == 200
    assert beats == [True]


@pytest.mark.unit
def test_sync_batching_keeps_awaitable_factories_on_the_running_loop():
    """An injected embedder can build a Future from the current running loop."""
    calls = []

    def embed(chunks):
        future = asyncio.get_running_loop().create_future()
        calls.append(len(chunks))
        future.set_result([[1.0]] * len(chunks))
        return future

    tree = TreeSegmenter({"EMBEDDING_BATCH_SIZE": 2}, [{"composite": "line"}] * 5, embed)
    assert [block["embedding"] for block in tree.blocks] == [[1.0]] * 5
    assert calls == [2, 2, 1]


@pytest.mark.unit
@pytest.mark.parametrize(("count", "width", "size"), [(4096, 32, 1), (500, 0, 1000), (2, 1, 15999)])
def test_within_budget_windows_are_retained(count, width, size):
    entries = [{"composite": "x" * size}] * count
    segmenter = TreeSegmenter({"UTTERANCE_EXPANSION_WIDTH": width}, entries, auto_embed=False)
    assert len(segmenter.blocks[-1]["convo"]) == (width + 1) * size + width
