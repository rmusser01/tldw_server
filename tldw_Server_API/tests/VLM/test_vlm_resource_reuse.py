"""Exercise registry-selected VLMs without downloading models."""

import io
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import ModuleType, SimpleNamespace

import pymupdf
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM.backends.docling_vlm import DoclingVLMBackend
from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM.backends.hf_table_transformer import (
    HFTableTransformerBackend,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM.registry import (
    get_backend,
    list_backends,
)

HF = "hf_table_transformer"


def _detector(name: str | None = HF) -> HFTableTransformerBackend:
    backend = get_backend(name)
    assert isinstance(backend, HFTableTransformerBackend)
    return backend


def _document(tmp_path: Path, pages: int) -> str:
    """Build a real PDF so page-limit checks run before the fake converter."""
    path = tmp_path / f"{pages}.pdf"
    with pymupdf.open() as document:
        for _ in range(pages):
            document.new_page()
        document.save(path)
    return str(path)


def _converter() -> DoclingVLMBackend:
    backend = get_backend("docling")
    assert isinstance(backend, DoclingVLMBackend)
    return backend


@pytest.fixture
def providers(monkeypatch):
    """Count actual provider construction and retain only weak references."""
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", (8, 8)).save(image, "PNG")
    state = SimpleNamespace(
        png=image.getvalue(),
        processors=[],
        models=[],
        converters=[],
        calls=[],
        fail=False,
        entered=Event(),
        release=Event(),
        block=False,
    )

    class Processor:
        @classmethod
        def from_pretrained(cls, name, *, revision):
            instance = cls()
            state.processors.append(weakref.ref(instance))
            return instance

        def __call__(self, *, images, return_tensors):
            return {"size": images.size}

        def post_process_object_detection(self, output, *, threshold, target_sizes):
            state.calls.append((output, threshold))
            return [{"scores": [], "labels": [], "boxes": []}]

    class Model:
        identity: tuple[str, str | None]

        @classmethod
        def from_pretrained(cls, name, *, revision):
            if state.fail:
                raise OSError("load failed")
            instance = cls()
            instance.identity = (name, revision)
            state.models.append(weakref.ref(instance))
            return instance

        def __call__(self, *, size):
            if state.block and self.identity[0] == "first":
                if state.entered.is_set() and not state.release.is_set():
                    raise RuntimeError("overlapping inference")
                state.entered.set()
                if not state.release.wait(10):
                    raise TimeoutError("inference stalled")
            return self.identity

    class Converter:
        def __init__(self):
            state.converters.append(weakref.ref(self))

        def convert(self, path):
            with pymupdf.open(path) as document:
                table = SimpleNamespace(page=len(document))
            return SimpleNamespace(document=SimpleNamespace(tables=[table]))

    class Transformers(ModuleType):
        AutoImageProcessor = Processor
        TableTransformerForObjectDetection = Model
        AutoModelForObjectDetection = Model

    class Docling(ModuleType):
        DocumentConverter = Converter

    monkeypatch.setitem(sys.modules, "transformers", Transformers("transformers"))
    monkeypatch.setitem(sys.modules, "docling.document_converter", Docling("docling.document_converter"))
    monkeypatch.setenv("VLM_TABLE_MODEL_NAME", "first")
    monkeypatch.setenv("VLM_TABLE_REVISION", "v1")
    monkeypatch.setenv("VLM_TABLE_THRESHOLD", "0.9")
    return state


@pytest.mark.asyncio
async def test_two_pdfs_share_one_detector_for_explicit_and_automatic_selection(monkeypatch, providers):
    import pymupdf

    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda _: "Example")
    for index, selection in enumerate((HF, "auto")):
        with pymupdf.open() as doc:
            doc.new_page(width=72, height=72).insert_text((6, 18), str(index))
            data = doc.tobytes()
        result = await pdf.process_pdf_task(
            file_bytes=data,
            filename=f"{index}.pdf",
            enable_vlm=True,
            vlm_backend=selection,
            perform_analysis=False,
            perform_chunking=False,
        )
        assert result["analysis_details"]["vlm"]["pages_scanned"] == 1
    assert len(providers.calls) == 2
    assert len(providers.processors) == len(providers.models) == 1


def test_concurrent_first_use_serializes_inference_and_preserves_page_context(providers):
    start = Barrier(4, timeout=10)
    providers.block = True

    def scan(page):
        backend = _detector()
        start.wait()
        extra = backend.process_image(providers.png, context={"page": page}).extra
        assert extra is not None
        return extra["page"]

    with ThreadPoolExecutor(max_workers=4) as threads:
        scans = [threads.submit(scan, page) for page in range(4)]
        try:
            assert providers.entered.wait(10)
            assert not any(scan.done() for scan in scans)
        finally:
            providers.release.set()
        assert [scan.result() for scan in scans] == list(range(4))
    assert len(providers.processors) == len(providers.models) == 1


def test_docling_reuses_converter_but_keeps_documents_separate(providers, tmp_path):
    assert list_backends()["docling"]["available"]
    assert list_backends()[HF]["available"]
    assert not (providers.models or providers.processors or providers.converters)
    for page in (1, 2):
        result = _converter().process_pdf(_document(tmp_path, page))
        assert result.detections[0].metadata["page"] == page
    limited = _converter().process_pdf(_document(tmp_path, 3), max_pages=1)
    assert limited.detections[0].metadata["page"] == 1
    assert limited.extra["pages_scanned"] == 1
    assert limited.extra["complete"] is False
    assert len(providers.converters) == 1


def test_failure_releases_partial_load_and_same_adapter_can_retry(providers):
    backend = _detector()
    providers.fail = True
    with pytest.raises(OSError, match="load failed"):
        backend.process_image(providers.png)
    assert providers.processors[0]() is None
    providers.fail = False
    backend.process_image(providers.png)
    _detector(None).process_image(providers.png)
    assert len(providers.processors) == 2
    assert len(providers.models) == 1


@pytest.mark.parametrize("fallback", [False, True])
def test_detector_passes_configured_revision_to_processor_and_model(monkeypatch, providers, fallback):
    """The same operator-selected revision must reach either model and its processor."""
    transformers = sys.modules["transformers"]
    if fallback:
        monkeypatch.delattr(type(transformers), "TableTransformerForObjectDetection")
    processor = transformers.AutoImageProcessor
    load = processor.from_pretrained
    revisions = []

    def record(name, *, revision):
        revisions.append((name, revision))
        return load(name, revision=revision)

    monkeypatch.setattr(processor, "from_pretrained", staticmethod(record))
    revision = "a" * 40
    backend = HFTableTransformerBackend("test-model", revision=revision)
    backend.process_image(providers.png)
    assert revisions == [("test-model", revision)]
    assert providers.calls == [(("test-model", revision), 0.9)]


def test_effective_configuration_and_idle_lru_eviction(monkeypatch, providers):
    original = _detector()
    original.process_image(providers.png)
    monkeypatch.setenv("VLM_TABLE_REVISION", "v2")
    _detector().process_image(providers.png)
    original.process_image(providers.png)
    monkeypatch.setenv("VLM_TABLE_THRESHOLD", "0.5")
    _detector().process_image(providers.png)
    assert providers.calls == [
        (("first", "v1"), 0.9),
        (("first", "v2"), 0.9),
        (("first", "v1"), 0.9),
        (("first", "v2"), 0.5),
    ]
    assert len(providers.models) == 3
    assert providers.models[0]() is not None
    assert providers.models[1]() is providers.processors[1]() is None
    monkeypatch.setenv("VLM_TABLE_MODEL_NAME", "second")
    _detector().process_image(providers.png)
    assert providers.calls[-1] == (("second", "v2"), 0.5)
    assert providers.models[0]() is None


def test_eviction_skips_model_in_use(monkeypatch, providers):
    providers.block = True
    with ThreadPoolExecutor(max_workers=1) as thread:
        scan = thread.submit(_detector(None).process_image, providers.png)
        try:
            assert providers.entered.wait(10)
            for name in ("second", "third"):
                monkeypatch.setenv("VLM_TABLE_MODEL_NAME", name)
                _detector(None).process_image(providers.png)
            assert providers.models[1]() is None
        finally:
            providers.release.set()
        scan.result()
    monkeypatch.setenv("VLM_TABLE_MODEL_NAME", "first")
    _detector(None).process_image(providers.png)
    assert len(providers.models) == 3


@pytest.mark.asyncio
async def test_shutdown_releases_loaded_resources_even_with_live_adapters(providers, tmp_path):
    from tldw_Server_API.app.services.shutdown_resource_cleanup import _shutdown_vlm_resources

    detector = _detector()
    converter = _converter()
    detector.process_image(providers.png)
    converter.process_pdf(_document(tmp_path, 1))
    assert providers.models[0]() is not None and providers.converters[0]() is not None
    await _shutdown_vlm_resources(guard_exceptions=(RuntimeError,))
    assert providers.models[0]() is providers.processors[0]() is providers.converters[0]() is None


def test_missing_providers_remain_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    assert get_backend() is None
    assert not list_backends()[HF]["available"]
    assert not list_backends()["docling"]["available"]


def test_shutdown_does_not_allow_waiting_miss_to_repopulate_cache(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM import resource_cache

    waiting = Event()
    wait = resource_cache._changed.wait

    def observe_wait():
        waiting.set()
        return wait(timeout=10)

    monkeypatch.setattr(resource_cache._changed, "wait", observe_wait)

    def third_request():
        with resource_cache.use_resource(("third",), object):
            pytest.fail("a pending cache miss allocated resources during shutdown")

    with ThreadPoolExecutor(max_workers=1) as thread:
        with resource_cache.use_resource(("one",), object), resource_cache.use_resource(("two",), object):
            pending = thread.submit(third_request)
            assert waiting.wait(10)
            resource_cache.clear_resources()
        with pytest.raises(RuntimeError, match="shutdown"):
            pending.result(timeout=10)


def test_listing_does_not_import_provider_runtimes(monkeypatch, providers):
    import builtins

    real_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name in ("transformers", "docling.document_converter"):
            pytest.fail(f"listing backends imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    assert list_backends()[HF]["available"]
    assert list_backends()["docling"]["available"]


def test_listing_does_not_initialize_unloaded_provider_package(monkeypatch, tmp_path):
    package = tmp_path / "docling"
    package.mkdir()
    (package / "__init__.py").write_text('raise RuntimeError("provider initialized")')
    (package / "document_converter.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "docling", raising=False)
    monkeypatch.delitem(sys.modules, "docling.document_converter", raising=False)

    assert list_backends()["docling"]["available"]
    assert "docling" not in sys.modules


def test_failed_load_wakes_peers_without_sharing_provider_traceback(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM import resource_cache

    loading = Event()
    joined = Event()
    reserve = resource_cache._reserve

    def observe_reservation(key):
        entry, owner = reserve(key)
        if not owner:
            joined.set()
        return entry, owner

    monkeypatch.setattr(resource_cache, "_reserve", observe_reservation)

    def load():
        loading.set()
        assert joined.wait(10)
        raise OSError("provider failed")

    def request():
        with resource_cache.use_resource(("failed",), load):
            pytest.fail("inference started after a failed load")

    with ThreadPoolExecutor(max_workers=2) as threads:
        owner = threads.submit(request)
        assert loading.wait(10)
        peer = threads.submit(request)
        with pytest.raises(OSError, match="provider failed"):
            owner.result(timeout=10)
        with pytest.raises(RuntimeError, match="VLM model load failed"):
            peer.result(timeout=10)
