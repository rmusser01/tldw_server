"""Exercise the MLX registry, HTTP event loop and worker adapters without model downloads."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tldw_Server_API.app.core.LLM_Calls.providers import mlx_provider as mp
from tldw_Server_API.tests.LLM_Local.test_mlx_management_api import _make_app_with_registry

Runtime = tuple[mp.MLXSessionRegistry, SimpleNamespace, dict[str, float]]
COLD = {"max_concurrent": 1, "warmup": False, "compile": False}
REQUEST = {
    "messages": [{"role": "user", "content": "sample"}],
    "max_tokens": 17,
    "temperature": 0.0,
    "top_p": 0.0,
    "top_k": 0,
}


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> Runtime:
    module = SimpleNamespace(load=lambda path, **kwargs: (path, object()), generate=lambda *args, **kwargs: "ok")
    registry = mp.MLXSessionRegistry()
    gauges: dict[str, float] = {}
    monkeypatch.setattr(registry, "_import_mlx", lambda: module)
    monkeypatch.setattr(registry, "_ensure_metrics", lambda: None)
    monkeypatch.setattr(mp, "get_mlx_registry", lambda: registry)
    monkeypatch.setattr(mp, "set_gauge", gauges.__setitem__)
    monkeypatch.setattr(mp, "increment_counter", lambda *args, **kwargs: None)
    monkeypatch.setattr(mp, "observe_histogram", lambda *args, **kwargs: None)
    return registry, module, gauges


@pytest.mark.asyncio
async def test_load_and_warmup_let_an_unrelated_request_run_before_publication(runtime: Runtime) -> None:
    registry, module, _ = runtime
    app = _make_app_with_registry(registry)
    url = "/api/v1/llm/providers/mlx"
    loop_thread = threading.get_ident()
    events = [(threading.Event(), threading.Event()) for _ in range(2)]
    workers = []

    @app.get("/fast")
    async def fast() -> int:
        return threading.get_ident()

    def pause(phase: int) -> None:
        workers.append(threading.get_ident())
        started, resume = events[phase]
        started.set()
        if not resume.wait(3):
            raise RuntimeError("blocked event loop")

    def load(path: str, **kwargs: Any) -> tuple[str, object]:
        pause(0)
        return path, object()

    def generate(*args, **kwargs) -> str:
        pause(1)
        return "ready"

    module.load, module.generate = load, generate
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.post(url + "/load", json={"model_path": "new", "warmup": True}))
        try:
            for started, resume in events:
                assert await asyncio.to_thread(started.wait, 3)  # nosec B101
                assert (await client.get("/fast")).json() == loop_thread  # nosec B101
                assert not request.done()  # nosec B101
                assert registry.status()["active"] is False  # nosec B101
                resume.set()
        finally:
            for _, resume in events:
                resume.set()
            result = await request
    assert workers[0] == workers[1] != loop_thread  # nosec B101
    assert result.status_code == 200 and result.json()["model"] == "new"  # nosec B101
    assert result.json()["warmup_completed"] is True  # nosec B101


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("replacement", [None, "new"])
def test_later_lifecycle_action_wins_over_old_load(runtime: Runtime, fail: bool, replacement: str | None) -> None:
    registry, module, gauges = runtime
    entered, release = threading.Event(), threading.Event()
    registry.load(model_path="previous", overrides=COLD)

    def load(path: str, **kwargs: Any) -> tuple[str, object]:
        if path == "slow":
            entered.set()
            assert release.wait(3)  # nosec B101
            if fail:
                raise RuntimeError("older load failed")
        return path, object()

    module.load = load
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(registry.load, model_path="slow", overrides={**COLD, "max_concurrent": 3})
        try:
            assert entered.wait(3)  # nosec B101
            if replacement is None:
                registry.unload()
            else:
                registry.load(model_path=replacement, overrides=COLD)
        finally:
            release.set()
        if fail:
            with pytest.raises(mp.ChatProviderError):
                future.result(timeout=3)
        else:
            assert future.result(timeout=3)["model"] == replacement  # nosec B101
    assert registry.status()["model"] == replacement  # nosec B101
    assert gauges["mlx_active_sessions"] == float(replacement is not None)  # nosec B101
    assert gauges["mlx_max_concurrent"] == registry.status()["max_concurrent"] == 1  # nosec B101


def test_unload_during_post_load_metrics_cannot_leave_stale_gauges(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, _, gauges = runtime
    entered, release = threading.Event(), threading.Event()

    def pause_metrics(*args, **kwargs) -> None:
        entered.set()
        assert release.wait(3)  # nosec B101

    monkeypatch.setattr(mp, "observe_histogram", pause_metrics)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(registry.load, model_path="old", overrides=COLD)
        try:
            assert entered.wait(3)  # nosec B101
            registry.unload()
        finally:
            release.set()
        future.result(timeout=3)
    assert not registry.status()["active"] and gauges["mlx_active_sessions"] == 0  # nosec B101


def test_direct_lease_keeps_its_slot_and_gauge_through_unload_and_swap(runtime: Runtime) -> None:
    registry, _, gauges = runtime
    registry.load(model_path="old", overrides=COLD)
    with registry.session_scope() as old:
        registry.load(model_path="new", overrides=COLD)
        assert old.model_id == "old"  # nosec B101
        with pytest.raises(mp.ChatRateLimitError), registry.session_scope():
            pytest.fail("second lease admitted")
        registry.unload()
        assert gauges["mlx_requests_inflight"] == 1 and gauges["mlx_active_sessions"] == 0  # nosec B101
        registry.load(model_path="next", overrides=COLD)
        with pytest.raises(mp.ChatRateLimitError), registry.session_scope():
            pytest.fail("unload released the slot too early")
    assert gauges["mlx_requests_inflight"] == 0  # nosec B101
    with registry.session_scope() as current:
        assert current.model_id == "next"  # nosec B101


def test_explicit_templates_can_render_simultaneously_without_mutation() -> None:
    together = threading.Barrier(3)

    class Tokenizer:
        chat_template = "default"

        def apply_chat_template(self, messages, *, chat_template=None, tokenize=False, add_generation_prompt=True):
            together.wait(timeout=3)
            return f"{chat_template or self.chat_template}/{self.chat_template}"

    tokenizer = Tokenizer()
    with ThreadPoolExecutor(max_workers=3) as pool:
        calls = [pool.submit(mp._messages_to_prompt, [], tokenizer, None, template) for template in ("a", "b", None)]
        results = [call.result(timeout=4) for call in calls]
    assert results == ["a/default", "b/default", "default/default"]  # nosec B101
    assert tokenizer.chat_template == "default"  # nosec B101


@pytest.mark.parametrize("fail", [False, True])
def test_legacy_tokenizer_restores_template_before_other_callers(fail: bool) -> None:
    entered, release = threading.Event(), threading.Event()
    ready = threading.Barrier(3)

    class Legacy:
        chat_template = "default"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            if messages[0]["content"] == "first":
                entered.set()
                assert release.wait(3)  # nosec B101
                if fail:
                    raise ValueError("format failed")
            return self.chat_template

    tokenizer = Legacy()

    def render(name: str, override: str | None) -> str:
        if name != "first":
            ready.wait(timeout=3)
        return mp._messages_to_prompt([{"role": "user", "content": name}], tokenizer, None, override)

    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(render, "first", "a")
        try:
            assert entered.wait(3)  # nosec B101
            second = pool.submit(render, "second", "b")
            plain = pool.submit(render, "plain", None)
            ready.wait(timeout=3)
        finally:
            release.set()
        assert first.result(timeout=3) == ("[user] first" if fail else "a")  # nosec B101
        assert second.result(timeout=3) == "b" and plain.result(timeout=3) == "default"  # nosec B101
    assert tokenizer.chat_template == "default"  # nosec B101


@pytest.mark.parametrize("mode", ["chat", "stream", "fallback", "warmup"])
def test_supported_generation_controls_survive_signature_filtering(runtime: Runtime, mode: str) -> None:
    registry, module, _ = runtime
    seen = []

    def limited(model, tokenizer, prompt, *, max_tokens=999, temp=0.7, top_k=10, top_p=1.0):
        seen.append((max_tokens, temp, top_k, top_p))
        return iter(["bounded"]) if mode == "stream" else "bounded"

    if mode == "stream":
        module.generate_stream = limited
    else:
        module.generate = limited
    registry.load(model_path="model", overrides={**COLD, "warmup": mode == "warmup"})
    if mode == "warmup":
        assert seen == [(1, 0.1, 10, 1.0)]  # nosec B101
        return
    adapter = mp.MLXChatAdapter()
    if mode == "chat":
        assert adapter.chat(REQUEST, timeout=2)["choices"][0]["message"]["content"] == "bounded"  # nosec B101
    else:
        assert "bounded" in "".join(adapter.stream(REQUEST, timeout=2))  # nosec B101
    assert seen == [(17, 0.0, 0, 0.0)]  # nosec B101


@pytest.mark.parametrize("mode", ["chat", "stream", "fallback", "warmup"])
def test_backend_type_error_is_not_retried_or_replayed(runtime: Runtime, mode: str) -> None:
    registry, module, _ = runtime
    calls = []

    def broken(*args, **kwargs):
        calls.append("invoked")
        raise TypeError("internal got an unexpected keyword argument 'verbose'")

    if mode == "stream":
        module.generate_stream = broken
        module.generate = lambda *args, **kwargs: calls.append("fallback") or "replay"
    else:
        module.generate = broken
    if mode == "warmup":
        with pytest.raises(mp.ChatProviderError) as exc_info:
            registry.load(model_path="model", overrides={**COLD, "warmup": True})
    else:
        registry.load(model_path="model", overrides={**COLD, "warmup": False})
        with pytest.raises(mp.ChatProviderError) as exc_info:
            if mode == "chat":
                mp.MLXChatAdapter().chat(REQUEST, timeout=2)
            else:
                list(mp.MLXChatAdapter().stream(REQUEST, timeout=2))
    assert exc_info.value.provider == "mlx"
    assert calls == ["invoked"]


def test_variadic_wrapper_can_forward_warmup_and_chat_to_a_bounded_generator(runtime: Runtime) -> None:
    registry, module, _ = runtime
    seen = []

    def bounded(*, max_tokens: int) -> str:
        seen.append(max_tokens)
        return "ok"

    def forward(model, tokenizer, prompt, **kwargs):
        return bounded(**kwargs)

    module.generate = forward
    registry.load(model_path="model", overrides={**COLD, "warmup": True})
    response = mp.MLXChatAdapter().chat({"messages": REQUEST["messages"], "max_tokens": 23}, timeout=2)
    assert response["choices"][0]["message"]["content"] == "ok"
    assert seen == [1, 23]


def test_opaque_generator_gets_requested_controls_once(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, module, _ = runtime
    calls = []

    class Opaque:
        @property
        def __signature__(self):
            raise ValueError("no signature")

        def __call__(self, *args, **kwargs):
            calls.append(kwargs)
            return "ok"

    monkeypatch.setattr(module, "generate", Opaque())
    registry.load(model_path="model", overrides=COLD)
    response = mp.MLXChatAdapter().chat(REQUEST, timeout=2)
    assert response["choices"][0]["message"]["content"] == "ok"
    assert calls == [{"max_tokens": 17, "temp": 0.0, "top_p": 0.0, "top_k": 0}]


def test_variadic_tokenizer_with_readonly_chat_template_forwards_override() -> None:
    seen: list[dict[str, Any]] = []

    class _ReadOnlyTemplateTokenizer:
        @property
        def chat_template(self) -> str:
            return "default"

        def apply_chat_template(self, messages, *args, **kwargs) -> str:
            seen.append(kwargs)
            return f"rendered:{kwargs.get('chat_template')}"

    prompt = mp._messages_to_prompt(
        [{"role": "user", "content": "hi"}],
        _ReadOnlyTemplateTokenizer(),
        None,
        "custom-template",
    )
    assert prompt == "rendered:custom-template"
    assert seen and seen[0]["chat_template"] == "custom-template"
