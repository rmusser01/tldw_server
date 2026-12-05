"""Offline lifecycle tests using the real NeMo loaders and transcription entry points."""

from __future__ import annotations

import sys
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from types import ModuleType, SimpleNamespace

import pytest

from tldw_Server_API.app.core.exceptions import STTExecutionUnsupportedError
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Nemo as nemo
from tldw_Server_API.tests.Audio.test_stt_execution_plan_local import _plan, _route

pytestmark = pytest.mark.unit


class Model:
    dtype = "float32"
    device = "cpu"

    def __init__(self):
        self.entered = Event()
        self.finish = Event()
        self.moved_during_inference = False

    def cpu(self):
        if self.entered.is_set() and not self.finish.is_set():
            self.moved_during_inference = True
        return self

    def to(self, **kwargs):
        return self

    def eval(self):
        pass

    def change_decoding_strategy(self, strategy):
        pass

    def transcribe(self, *args, **kwargs):
        self.entered.set()
        if not self.finish.wait(5):
            raise TimeoutError("timed out waiting for transcription finish signal")
        return ["transcript"]


@pytest.fixture
def offline(monkeypatch, tmp_path):
    asr = ModuleType("nemo.collections.asr")
    collections = ModuleType("nemo.collections")
    collections.asr = asr
    package = ModuleType("nemo")
    package.collections = collections
    for module in (package, collections, asr):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(nemo, "_model_cache", {})
    monkeypatch.setattr(nemo, "get_stt_config", lambda: {})
    monkeypatch.setattr(nemo, "_get_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(nemo, "_get_torch", lambda **kwargs: SimpleNamespace(float32="float32"))
    monkeypatch.setenv("NEMO_CACHE_DIR", str(tmp_path))

    def install(load):
        cls = SimpleNamespace(from_pretrained=load, restore_from=load)
        asr.models = SimpleNamespace(EncDecMultiTaskModel=cls, EncDecRNNTBPEModel=cls)

    return install


def loader(provider, plan_path=None):
    load = getattr(nemo, f"load_{provider}_model")
    if plan_path is None:
        return load
    kwargs = {"model_path": str(plan_path), "device": "cpu", "allow_download": False}
    return lambda: load(**kwargs)


@pytest.mark.parametrize(
    ("planned", "providers"),
    [(False, ("canary", "parakeet")), (True, ("canary", "parakeet")), (True, ("canary", "canary"))],
)
def test_same_identity_shares_load_while_different_identities_progress(offline, tmp_path, planned, providers):
    entered = Barrier(2, timeout=3)
    callers = Barrier(4, timeout=3)
    counts = Counter()
    count_lock = Lock()

    def load(identity, **kwargs):
        with count_lock:
            counts[identity] += 1
        entered.wait()
        return Model()

    offline(load)
    requests = []
    for index, provider in enumerate(providers):
        path = tmp_path / f"{provider}-{index}.nemo"
        path.touch()
        requests.append(loader(provider, path if planned else None))

    def request(load):
        callers.wait()
        return load()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(request, load) for load in requests for _ in range(2)]
        first, same_first, second, same_second = [f.result(timeout=6) for f in futures]
    assert first is same_first and second is same_second
    assert first is not None and second is not None and first is not second
    assert sorted(counts.values()) == [1, 1]


@pytest.mark.parametrize("provider", ["canary", "parakeet"])
@pytest.mark.parametrize("planned", [False, True])
def test_failed_load_can_retry(offline, tmp_path, provider, planned):
    path = tmp_path / "artifact.nemo"
    path.touch()
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("offline loader failed")
        return Model()

    offline(flaky)
    load = loader(provider, path if planned else None)
    if planned:
        with pytest.raises(STTExecutionUnsupportedError):
            load()
    else:
        assert load() is None
    assert isinstance(load(), Model)
    assert len(calls) == 2


@pytest.mark.parametrize("provider", ["canary", "parakeet"])
@pytest.mark.parametrize("planned", [False, True])
def test_unload_during_transcription_preserves_borrowed_model(offline, tmp_path, provider, planned):
    model = Model()
    offline(lambda *args, **kwargs: model)
    path = tmp_path / f"{provider}.nemo"
    path.touch()
    plan = None
    if planned:
        route = _route(provider=provider, model_label=provider, backend="nemo", device="cpu", dtype="float32")
        plan = _plan(
            route,
            runtime_settings=(
                ("device", "cpu"),
                ("dtype", "float32"),
                ("model_path", str(path)),
                ("variant", "standard"),
            ),
        )
    transcribe = getattr(nemo, f"transcribe_with_{provider}")
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(transcribe, "input.wav", execution_plan=plan)
        try:
            assert model.entered.wait(3)
            nemo.unload_nemo_models()
            assert not nemo._model_cache
            assert not model.moved_during_inference
        finally:
            model.finish.set()
        result = active.result(timeout=3)
    assert (result.artifact["text"] if planned else result) == "transcript"


def test_unload_during_load_does_not_republish_evicted_model(offline):
    entered, finish = Event(), Event()
    models = []

    def load(*args, **kwargs):
        model = Model()
        models.append(model)
        if len(models) == 1:
            entered.set()
            assert finish.wait(5)
        return model

    offline(load)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(nemo.load_canary_model)
        try:
            assert entered.wait(3)
            nemo.unload_nemo_models()
        finally:
            finish.set()
        assert first.result(timeout=3) is models[0]
    assert not nemo._model_cache
    assert nemo.load_canary_model() is not models[0]


def test_onnx_respects_ort_device_without_torch_cuda(offline, monkeypatch):
    requested = []
    monkeypatch.setattr(nemo, "get_stt_config", lambda: {"nemo_device": "cuda"})

    def onnx(device):
        requested.append(device)
        return Model()

    monkeypatch.setattr(nemo, "_load_parakeet_onnx", onnx)
    assert isinstance(nemo.load_parakeet_model("onnx"), Model)
    assert requested == ["cuda"]


def test_mlx_fallback_and_explicit_standard_share_resolved_cpu_model(offline, monkeypatch):
    opened = []
    monkeypatch.setattr(nemo.sys, "platform", "linux")

    def load(name):
        opened.append(name)
        return Model()

    offline(load)
    assert nemo.load_parakeet_model("mlx") is nemo.load_parakeet_model("standard")
    assert len(opened) == 1


@pytest.mark.parametrize("provider", ["canary", "parakeet"])
def test_default_hub_load_and_explicit_cpu_share_one_model(offline, provider):
    opened = []

    def load(name):
        opened.append(name)
        return Model()

    offline(load)
    load_model = getattr(nemo, f"load_{provider}_model")
    assert load_model() is load_model(device="cpu")
    assert len(opened) == 1


def test_unload_releases_idle_models(offline):
    offline(lambda *args, **kwargs: Model())
    idle = weakref.ref(nemo.load_canary_model())
    assert idle() is not None
    nemo.unload_nemo_models()
    assert idle() is None


@pytest.mark.parametrize("controlled", [False, True])
def test_immediate_retry_on_settled_future_does_not_observe_stale_failure(offline, controlled):
    entered, release = Event(), Event()
    calls = []
    retry_outcomes = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            if not release.wait(5):
                raise TimeoutError("timed out waiting to release failing load")
            raise RuntimeError("transient hub failure")
        return Model()

    offline(flaky)
    load_model = (lambda: nemo.load_canary_model(device="cpu")) if controlled else nemo.load_canary_model
    key = nemo._standard_nemo_key("canary", "cpu")

    def retry_immediately(_done_future):
        try:
            retry_outcomes.append(("ok", load_model()))
        except Exception as exc:
            retry_outcomes.append(("err", exc))

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(load_model)
        try:
            assert entered.wait(3)
            with nemo._model_cache_lock:
                in_flight = nemo._model_loads[key][1]
            in_flight.add_done_callback(retry_immediately)
        finally:
            release.set()
        if controlled:
            with pytest.raises(STTExecutionUnsupportedError):
                first.result(timeout=3)
        else:
            assert first.result(timeout=3) is None

    assert len(retry_outcomes) == 1
    assert retry_outcomes[0][0] == "ok"
    assert isinstance(retry_outcomes[0][1], Model)
    assert len(calls) == 2


@pytest.mark.parametrize("provider", ["canary", "parakeet"])
@pytest.mark.parametrize("first_mode", ["legacy", "controlled"])
def test_overlapping_legacy_and_controlled_failure_preserve_caller_contracts(offline, provider, first_mode):
    entered, joined, release = Event(), Event(), Event()
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        entered.set()
        if not release.wait(5):
            raise TimeoutError("timed out waiting to release failing load")
        raise RuntimeError("hub unavailable")

    offline(fail)
    load_fn = getattr(nemo, f"load_{provider}_model")
    legacy_call = load_fn
    controlled_call = lambda: load_fn(device="cpu")
    first_call, second_call = (
        (legacy_call, controlled_call) if first_mode == "legacy" else (controlled_call, legacy_call)
    )
    key = nemo._standard_nemo_key(provider, "cpu")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(first_call)
        try:
            assert entered.wait(3)
            with nemo._model_cache_lock:
                in_flight = nemo._model_loads[key][1]
            orig_result = in_flight.result

            def wait_after_join(*args, **kwargs):
                joined.set()
                return orig_result(*args, **kwargs)

            in_flight.result = wait_after_join
            second = pool.submit(second_call)
            assert joined.wait(3)
        finally:
            release.set()

        legacy_future, controlled_future = (first, second) if first_mode == "legacy" else (second, first)
        assert legacy_future.result(timeout=3) is None
        with pytest.raises(STTExecutionUnsupportedError):
            controlled_future.result(timeout=3)

    assert len(calls) == 1
