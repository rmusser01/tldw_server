"""Exercise the registered OCR step with synchronous providers and real workflow paths."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry as providers
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.types import OCRBlock, OCRResult
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.media import documents

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture
def step(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "is_test_mode", lambda: False)
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("OCR_PAGE_CONCURRENCY", "2")
    monkeypatch.setattr(documents, "resolve_artifacts_dir", lambda _: tmp_path / "artifacts")
    image = tmp_path / "scan page.png"
    image.write_bytes(b"page")
    config = {"file_uri": image.as_uri(), "engine": "scanner", "language": "fra", "save_artifact": True}
    return registry.get_adapter("ocr"), config


class _Scanner:
    name = "scanner"

    def __init__(self, cap=1):
        self.cap = cap
        self.calls = []

    def describe(self):
        return {"backend_concurrency_cap": self.cap}

    def ocr_image(self, data, *, lang):
        self.calls.append((data, lang, threading.get_ident()))
        return "résumé"

    def ocr_image_structured(self, data, *, lang, output_format, prompt_preset):
        text = self.ocr_image(data, lang=lang)
        return OCRResult(
            text=text,
            format=output_format,
            blocks=[OCRBlock(text="first")],
            meta={"backend": self.name, "preset": prompt_preset},
            warnings=["provider warning"],
        )


@pytest.mark.parametrize("structured", [False, True])
async def test_registered_results_and_artifact_run_after_inference(step, monkeypatch, tmp_path, structured):
    adapter, config = step
    backend = _Scanner()
    lookups = []

    def resolve(name):
        lookups.append((name, threading.get_ident()))
        return backend

    monkeypatch.setattr(providers, "get_backend", resolve)
    if structured:
        config.update(output_format="json", prompt_preset="layout")
    artifacts = []
    result = await adapter(config, {"step_run_id": "scan", "add_artifact": lambda **data: artifacts.append(data)})
    assert result["text"] == "résumé"
    assert result["format"] == ("json" if structured else "text")
    assert result["warnings"] == ["provider warning"]
    if structured:
        assert result["blocks"][0]["text"] == "first"
        assert result["meta"]["preset"] == "layout"
    else:
        assert result["meta"] == {"backend": "scanner", "language": "fra", "preset": None}
    path = tmp_path / "artifacts" / "ocr_result.txt"
    assert path.read_text(encoding="utf-8") == "résumé"
    assert artifacts == [
        {
            "type": "ocr_text",
            "uri": f"file://{path}",
            "size_bytes": len("résumé".encode()),
            "mime_type": "text/plain",
            "metadata": {"backend": "scanner", "format": result["format"]},
        }
    ]
    assert lookups[0][0] == "scanner"
    assert lookups[0][1] != threading.get_ident()
    assert backend.calls[0][:2] == (b"page", "fra")
    assert backend.calls[0][2] != threading.get_ident()


class _PausedScanner(_Scanner):
    def __init__(self, cap=1, target=1):
        super().__init__(cap)
        self.loop = asyncio.get_running_loop()
        self.target = target
        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.guard = threading.Lock()
        self.active = self.peak = self.cleaned = 0

    def ocr_image(self, data, *, lang):
        with self.guard:
            self.active += 1
            self.peak = max(self.active, self.peak)
            if self.active == self.target:
                self.loop.call_soon_threadsafe(self.entered.set)
        try:
            if not self.release.wait(2):
                raise TimeoutError("blocked event loop")
            return super().ocr_image(data, lang=lang)
        finally:
            with self.guard:
                self.active -= 1
                self.cleaned += 1


@pytest.mark.parametrize(("global_cap", "backend_cap", "expected"), [(1, 3, 1), (3, 1, 1), (3, 2, 2)])
async def test_heartbeat_and_inference_bound(step, monkeypatch, global_cap, backend_cap, expected):
    adapter, config = step
    monkeypatch.setenv("OCR_PAGE_CONCURRENCY", str(global_cap))
    backend = _PausedScanner(backend_cap, expected)
    monkeypatch.setattr(providers, "get_backend", lambda _: backend)
    tasks = [asyncio.create_task(adapter(config, {})) for _ in range(4)]
    try:
        await asyncio.wait_for(backend.entered.wait(), timeout=3)
        assert await adapter({}, {}) == {"error": "missing_image_uri", "text": ""}
        assert backend.active == expected
    finally:
        backend.release.set()
        results = await asyncio.gather(*tasks)
    assert backend.peak == expected
    assert backend.cleaned == 4
    assert [result["text"] for result in results] == ["résumé"] * 4


async def test_task_cancel_retains_slot_and_skips_late_artifacts(step, monkeypatch, tmp_path):
    adapter, config = step
    backend = _PausedScanner()
    monkeypatch.setattr(providers, "get_backend", lambda _: backend)
    artifacts = []
    context = {"add_artifact": lambda **data: artifacts.append(data)}
    first = asyncio.create_task(adapter(config, context))
    try:
        await asyncio.wait_for(backend.entered.wait(), timeout=3)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, timeout=0.5)
        waiting = asyncio.create_task(adapter(config, context))
        await asyncio.sleep(0.05)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert backend.peak == backend.active == 1
    finally:
        backend.release.set()
        await asyncio.gather(first, return_exceptions=True)
    assert (await asyncio.wait_for(adapter(config, {}), timeout=2))["text"] == "résumé"
    assert backend.cleaned == 2
    assert not artifacts
    assert not (tmp_path / "artifacts").exists()


async def test_cancel_while_reading_never_starts_provider(step, monkeypatch):
    adapter, config = step
    backend = _Scanner()
    monkeypatch.setattr(providers, "get_backend", lambda _: backend)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    stop = threading.Event()
    original = Path.read_bytes

    def pause_read(path):
        loop.call_soon_threadsafe(started.set)
        stop.wait(2)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", pause_read)
    task = asyncio.create_task(adapter(config, {"is_cancelled": stop.is_set}))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
    finally:
        stop.set()
    assert await task == {"__status__": "cancelled"}
    assert not backend.calls


async def test_workflow_cancel_suppresses_completed_output(step, monkeypatch, tmp_path):
    adapter, config = step
    backend = _PausedScanner()
    monkeypatch.setattr(providers, "get_backend", lambda _: backend)
    stop = threading.Event()
    artifacts = []
    task = asyncio.create_task(
        adapter(config, {"is_cancelled": stop.is_set, "add_artifact": lambda **kw: artifacts.append(kw)})
    )
    try:
        await asyncio.wait_for(backend.entered.wait(), timeout=3)
        stop.set()
    finally:
        backend.release.set()
    assert await task == {"__status__": "cancelled"}
    assert backend.cleaned == 1
    assert not artifacts
    assert not (tmp_path / "artifacts").exists()


async def test_registered_input_and_provider_failures(step, monkeypatch, tmp_path):
    adapter, config = step
    assert await adapter({"image_uri": "../denied"}, {}) == {"error": "invalid_image_path", "text": ""}
    assert await adapter({"image_uri": "missing"}, {}) == {"error": "image_not_found", "text": ""}
    monkeypatch.setattr(providers, "get_backend", lambda _: None)
    assert await adapter(config, {}) == {"error": "ocr_backend_unavailable", "text": ""}

    def fail(_):
        raise RuntimeError("private provider endpoint")

    monkeypatch.setattr(providers, "get_backend", fail)
    assert await adapter(config, {}) == {"error": "ocr_error", "text": ""}
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize(("environment", "expected"), [(None, 3), ("2", 2), ("invalid", 1), ("0", 1)])
async def test_runtime_concurrency_uses_deployment_override(monkeypatch, environment, expected):
    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.core.config_sections.ocr_concurrency import ocr_page_concurrency

    monkeypatch.setattr(config, "loaded_config_data", {"OCR": {"page_concurrency_default": 3}})
    if environment is None:
        monkeypatch.delenv("OCR_PAGE_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("OCR_PAGE_CONCURRENCY", environment)
    assert ocr_page_concurrency() == expected


async def test_artifact_staging_off_loop_publishes_actual_format_on_caller(step, monkeypatch):
    adapter, config = step
    config.update(output_format="json")
    loop_id = threading.get_ident()
    writes = []
    registered = []

    class TextOnly(_Scanner):
        def ocr_image_structured(self, *args, **kwargs):
            return OCRResult(text="plain", format="text", meta={"backend": self.name}, warnings=["plain fallback"])

    monkeypatch.setattr(providers, "get_backend", lambda _: TextOnly())
    original = Path.write_text

    def observe(path, text, **kwargs):
        writes.append(threading.get_ident())
        return original(path, text, **kwargs)

    def publish(**artifact):
        registered.append((threading.get_ident(), artifact["metadata"]["format"]))

    monkeypatch.setattr(Path, "write_text", observe)
    result = await adapter(config, {"add_artifact": publish})
    assert result["warnings"] == ["plain fallback"]
    assert registered == [(loop_id, "text")]
    assert writes and loop_id not in writes


async def test_cancel_during_artifact_staging_preserves_previous_file(step, monkeypatch, tmp_path):
    adapter, config = step
    monkeypatch.setattr(providers, "get_backend", lambda _: _Scanner())
    directory = tmp_path / "artifacts"
    directory.mkdir()
    original = directory / "ocr_result.txt"
    original.write_text("previous", encoding="utf-8")
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    stop = threading.Event()
    write = Path.write_text

    def blocked(path, text, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        stop.wait(2)
        return write(path, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", blocked)
    artifacts = []
    task = asyncio.create_task(
        adapter(config, {"is_cancelled": stop.is_set, "add_artifact": lambda **kw: artifacts.append(kw)})
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
    finally:
        stop.set()
    assert await task == {"__status__": "cancelled"}
    assert original.read_text(encoding="utf-8") == "previous"
    assert list(directory.iterdir()) == [original]
    assert not artifacts


async def test_task_cancel_during_staging_discards_late_text(step, monkeypatch, tmp_path):
    adapter, config = step
    monkeypatch.setattr(providers, "get_backend", lambda _: _Scanner())
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    write = Path.write_text

    def blocked(path, text, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        release.wait(2)
        return write(path, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", blocked)
    artifacts = []
    task = asyncio.create_task(adapter(config, {"add_artifact": lambda **kw: artifacts.append(kw)}))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    async with asyncio.timeout(3):
        while any((tmp_path / "artifacts").iterdir()):
            await asyncio.sleep(0.01)
    assert not artifacts


async def test_cancel_before_executor_start_releases_admission(step, monkeypatch):
    adapter, config = step
    monkeypatch.setenv("OCR_PAGE_CONCURRENCY", "1")
    backend = _Scanner()
    monkeypatch.setattr(providers, "get_backend", lambda _: backend)
    entered = asyncio.Event()

    async def queue(_call):
        entered.set()
        await asyncio.Future()

    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "to_thread", queue)
        task = asyncio.create_task(adapter(config, {}))
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not backend.calls
    result = await asyncio.wait_for(adapter(config, {}), timeout=2)
    assert result["text"] == "résumé"


async def test_database_cancellation_reads_stay_off_loop_through_publication(step, monkeypatch):
    adapter, config = step
    monkeypatch.setattr(providers, "get_backend", lambda _: _Scanner())
    caller = threading.get_ident()
    probes = []
    artifacts = []

    def check():
        probes.append(threading.get_ident())
        return False

    result = await adapter(config, {"is_cancelled": check, "add_artifact": lambda **kw: artifacts.append(kw)})
    assert result["text"] == "résumé"
    assert len(artifacts) == 1
    assert probes and caller not in probes


async def test_waiting_for_capacity_checks_workflow_cancellation_off_loop(step, monkeypatch):
    adapter, config = step
    monkeypatch.setenv("OCR_PAGE_CONCURRENCY", "1")
    backend = _PausedScanner()
    monkeypatch.setattr(providers, "get_backend", lambda _: backend)
    running = asyncio.create_task(adapter(config, {}))
    caller = threading.get_ident()
    probes = []

    def check():
        probes.append(threading.get_ident())
        return len(probes) > 1

    try:
        await asyncio.wait_for(backend.entered.wait(), timeout=3)
        result = await asyncio.wait_for(adapter(config, {"is_cancelled": check}), timeout=1)
        assert result == {"__status__": "cancelled"}
        assert caller not in probes
    finally:
        backend.release.set()
        await running
