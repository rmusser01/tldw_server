"""Search and recommendation coverage for model variants and complete shard sets."""

import httpx
import pytest

from tldw_Server_API.app.core.LLM_Calls import huggingface_api as hf

GIB = 1024**3


def inventory(monkeypatch, variants):
    def handler(request):
        if request.url.path == "/api/models":
            return httpx.Response(200, json=[{"modelId": model} for model in variants])
        model = request.url.path.split("/")[3]
        return httpx.Response(200, json=variants[model])

    monkeypatch.setattr(
        hf, "create_async_client", lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


def gguf(path, size):
    return {"type": "file", "path": path, "size": size}


@pytest.mark.asyncio
async def test_search_sizes_one_complete_matching_variant(monkeypatch):
    inventory(
        monkeypatch,
        {
            "wrong-quant-fits": [gguf("m.Q8_0.gguf", GIB), gguf("m.Q4_K_M.gguf", 4 * GIB)],
            "variants": [gguf("m.Q4_K_M.gguf", 2 * GIB), gguf("m.Q8_0.gguf", 5 * GIB)],
            "shards": [
                gguf("q4/m.Q4_K_M-00002-of-00002.gguf", GIB),
                gguf("q4/m.Q4_K_M-00001-of-00002.gguf", GIB),
                gguf("large.gguf", 5 * GIB),
            ],
            "variant-directory": [gguf("Q4_K_M/model.gguf", 2 * GIB)],
            "single": [gguf("m.Q4_K_M.gguf", 3 * GIB)],
            "unrelated-folder": [gguf("Q4_K_M-experiment/m.Q8_0.gguf", 2 * GIB)],
        },
    )
    api = hf.HuggingFaceAPI()
    rows = await api.search_gguf_models(size_range=(1, 3), quantization="Q4_K_M")
    assert [r["modelId"] for r in rows] == ["variants", "shards", "variant-directory", "single"]  # nosec B101


@pytest.mark.asyncio
async def test_best_model_skips_unusable_inventories_including_its_size_only_fallback(monkeypatch):
    inventory(
        monkeypatch,
        {
            "empty": [],
            "unknown": [{"path": "m.gguf"}],
            "partial": [gguf("m-00002-of-00002.gguf", GIB)],
            "duplicate": [gguf("m-00001-of-00002.gguf", GIB)] * 2,
            "cross-directory": [gguf("a/m-00001-of-00002.gguf", GIB), gguf("b/m-00002-of-00002.gguf", GIB)],
            "out-of-order": [gguf("m-00003-of-00002.gguf", GIB), gguf("m-00002-of-00002.gguf", GIB)],
            "unknown-shard-size": [gguf("m-00002-of-00002.gguf", None), gguf("m-00001-of-00002.gguf", GIB)],
            "complete": [gguf("m.f16.gguf", 2 * GIB)],
        },
    )
    best = await hf.find_best_gguf_model("test", preferred_quant="Q4_K_M", max_size_gb=3)
    assert best == {"modelId": "complete"}  # nosec B101


@pytest.mark.asyncio
async def test_quant_only_can_match_complete_artifact_with_unknown_size(monkeypatch):
    inventory(
        monkeypatch,
        {
            "missing-shard": [gguf("m.Q5_K_M-00001-of-00002.gguf", None)],
            "complete": [gguf("m.Q5_K_M.gguf", None)],
        },
    )
    rows = await hf.HuggingFaceAPI().search_gguf_models(quantization="Q5_K_M")
    assert rows == [{"modelId": "complete"}]  # nosec B101


@pytest.mark.asyncio
async def test_tree_reads_all_shards_across_inventory_pages(monkeypatch):
    methods = []

    def handler(request):
        if request.url.path == "/api/models":
            return httpx.Response(200, json=[{"modelId": "paged"}])
        methods.append((request.url.params.get("recursive"), request.url.params.get("cursor")))
        if "cursor" in request.url.params:
            return httpx.Response(200, json=[gguf("m.Q4-00002-of-00002.gguf", GIB)])
        link = f'<{request.url.copy_set_param("cursor", "next")}>; rel="next"'
        return httpx.Response(200, json=[gguf("m.Q4-00001-of-00002.gguf", GIB)], headers={"Link": link})

    monkeypatch.setattr(
        hf, "create_async_client", lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    rows = await hf.HuggingFaceAPI().search_gguf_models(quantization="Q4", size_range=(2, 2))
    assert rows == [{"modelId": "paged"}]  # nosec B101
    assert methods == [("true", None), ("true", "next")]  # nosec B101


@pytest.mark.asyncio
async def test_incomplete_paginated_inventory_does_not_publish_partial_results(monkeypatch):
    async def handler(request):
        if request.url.path == "/api/models":
            return httpx.Response(200, json=[{"modelId": "partial"}])
        if "cursor" in request.url.params:
            return httpx.Response(500)
        link = f'<{request.url.copy_set_param("cursor", "page2")}>; rel="next"'
        return httpx.Response(200, json=[gguf("single.Q4.gguf", GIB)], headers={"Link": link})

    monkeypatch.setattr(
        hf, "create_async_client", lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    api = hf.HuggingFaceAPI()
    api.api_retry_delay = 0
    assert await api.search_gguf_models(size_range=(0, 3)) == []  # nosec B101
