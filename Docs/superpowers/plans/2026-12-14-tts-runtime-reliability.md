# Local TTS runtime reliability implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bound the Kokoro constructor's device wait, prevent concurrent use of one IndexTTS2/Qwen3 engine, and move four providers' blocking loads off the request loop without allowing overlapping loads after cancellation.

**Architecture:** Keep probe, generation and load ownership separate. Reuse `hold_tts_engine` for sequential native calls and cleanup, with a generation lock per live engine or the existing load lock per configured model. Publish loaded resources on the event loop, never from a worker that can outlive its caller.

**Tech Stack:** Python >=3.12, asyncio, concurrent.futures, AnyIO, pytest-asyncio; stub providers only.

**Spec:** [TASK-13905](../../../backlog/tasks/task-13905%20-%20Kokoro-s-device-probe-timeout-does-not-bound-the-adapter-constructor.md), [TASK-13906](../../../backlog/tasks/task-13906%20-%20Local-TTS-engine-calls-that-hold-no-lock-IndexTTS2-Qwen3-MLX-generation-and-the-Qwen3-pipeline-run-concurrently-on-one-engine.md), [TASK-13908](../../../backlog/tasks/task-13908%20-%20VibeVoice-Chatterbox-Dia-and-Higgs-load-their-models-on-the-event-loop-and-VibeVoice-downloads-them-there.md). Read with [cancellation ownership](2026-10-18-tts-cancellation-registry.md) and [cross-instance load locks](2026-10-22-tts-model-load-lock.md).

## Global Constraints

- Planning baseline: `origin/dev` at `7df9a0e8c2` on 2026-12-14. Line numbers below refer to this tree, not pending PRs. Do not implement against an unreviewed PR head.
- ADR check: ADR required: yes for shared ownership in TASK-13906/13908. ADR path: [ADR-344 (Proposed)](../../ADR/344-local-tts-engine-retirement.md). Eviction and destructive cleanup now have distinct lifetimes across adapters. [ADR-011](../../ADR/011-audio-api-semantics.md) remains unchanged. TASK-13905 alone requires no ADR.
- No live provider calls, downloads, real weights or accelerator requirements. Preserve existing offline checks, error types and sanitization. Never log request contents, references or credentials.
- Never use a process-wide synthesis lock. Distinct engines must still progress concurrently. Existing asyncio locks coordinate one event loop, not multiple processes. A timeout or cancellation cannot stop an already-running native call.
- Each new native site gets both plain task cancellation and AnyIO cancel-scope coverage. Start the second caller before cancelling the first. Verify queued state, not just absence of a second start after a sleep. Release gates in finally and bound all waits.
- No changes to TASK-13907, gateway metadata, WebUI, realtime VibeVoice or the resource-manager eviction policy. No cross-process download lock or new executor service.

## Lifecycle and lock order

Deliver three review units: Stage 1, Stages 2–3, Stages 4–5. Do not wait on #5326 for independent work.

1. Build privately → publish if still current → acquire by actual identity → drain → retire → close once. Retirement may start while busy: detach matching aliases immediately, reject new users and recheck queued callers after acquisition. Re-resolve outside the lock or return the existing unavailable error. Never replay emitted audio.
2. Only the loop mutates slots. Validate the slot identity or generation token after each registration await. Cancelled workers cannot publish; consume late errors and dispose abandoned owned resources. Never destroy borrowed objects.
3. Initialization guard (if needed) → adapter state → one leaf lock (destination, model load **or** generation). Release one leaf before taking another. Resolve/load before generation. Never call ensure_initialized while holding state, recursively acquire state on reload, or take state from a leaf. Keep the Kokoro thread guard independent of asyncio.
4. Release leaf locks before registry calls. Manager callbacks detach synchronously and schedule tracked retirement without waiting on state or generation. Drain retirement tasks outside registry locks. No worker acquires loop locks. Test reentrant eviction during registration and cancellation during close with bounded gates.

---

## Reconciliation and execution order

Compared all 726 open PRs by file and searched titles/bodies for task IDs and lock/probe terms. Checked files past the first 100 for all 12 large PRs. Read the relevant patches. No PR claimed these tasks or completed their acceptance criteria. Six directly touch the eight adapter/runtime files:

| Open PR at inspection | Intersection | Decision |
|---|---|---|
| [#4921](https://github.com/rmusser01/tldw_server/pull/4921) `57240b6058` | Streaming encoder/finalization across seven adapters, including the IndexTTS2 pull loop and Qwen3 transcoder | Not the Kokoro probe or model loads. Preserve writer bounds and finalization. Reconcile IndexTTS2 stream edits before Stage 2. |
| [#4923](https://github.com/rmusser01/tldw_server/pull/4923) `0aa2138b2e` | Dia and Higgs registration, active references and eviction | Preserve local engine snapshots and identity checks. Coordinate before extracting loaders in Stage 4. |
| [#4980](https://github.com/rmusser01/tldw_server/pull/4980) `02fa38d5b2` | IndexTTS2 validation and Qwen3 prompt reuse | Preserve normalized inputs and borrowed-file ownership; does not serialize native calls. |
| [#4981](https://github.com/rmusser01/tldw_server/pull/4981) `b8a391ca75` | Chatterbox, Higgs and VibeVoice reference processing | Moves decode work, not weight loading. Keep those changes independent. |
| [#4991](https://github.com/rmusser01/tldw_server/pull/4991) `a3a3206c0c` | Replaces Dia model/codec path, offloads synthesis | Extract the loader that actually lands, including processor and device setup. Do not reinstate the old model class. |
| [#5326](https://github.com/rmusser01/tldw_server/pull/5326) `eb70d5bd2d` | Replaces Qwen3 eager producer with demand-driven pulls, closes iterators and retains references | Its fresh `asyncio.Lock()` per stream cannot exclude a second caller on the same engine. Prefer landing it first; do not independently rewrite that producer while it is active. |

Adjacent only: #4919 pronunciation, #4946 realtime VibeVoice, #4990 registry health, #4922 and #4945 unrelated utility functions, #4992 Pocket/Lux reference lifetime. The latter is useful precedent, not coverage. The older audit's line numbers have drifted; use method names below.

**Order:** Start Stage 1 independently. Stage 2 establishes the generation helper for Stage 3. Stages 4 and 5 can proceed without Stage 3 if #5326 is pending. Keep the three backlog items separately reviewable. Before each slice fetch dev, check the listed PRs again and compare changed hunks to the live base:

```bash
git fetch origin dev
git log --oneline 7df9a0e8c2..origin/dev -- tldw_Server_API/app/core/TTS
for n in 4921 4923 4980 4981 4991 5326 5375; do
  gh pr view "$n" -R rmusser01/tldw_server --json number,state,headRefOid,mergeCommit
done
```

If an overlapping patch merged, use that base and run its tests too. If still open and changing the same block, coordinate or defer that block; do not mark the task done. If closed unmerged, use the current code and the explicit fallback below. Do not update someone else's branch.

**File map and commands:** Run from the worktree root with the project virtualenv activated. Use these variables throughout. All tests go through the production adapter entry point with native libraries stubbed.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TEST_MODE=1 TLDW_TEST_MODE=1 PYTHONPATH=.
T=tldw_Server_API/app/core/TTS
A=$T/adapters
S=tldw_Server_API/tests/TTS
C=$S/unit/test_tts_engine_lock_cancellation.py
Q=tldw_Server_API/tests/TTS_NEW/unit/adapters/test_qwen3_tts_adapter.py
python -m pytest -q "$C"
```

Baseline: 77 passed, 5 warnings on Python 3.12.13. This establishes existing coverage, not proof the new cases pass. `$C` owns the common cancellation harness; adapter suites own functional and output tests. No new dependencies.

## Stage 1: Bound the Kokoro probe (TASK-13905)

**Status:** Complete\
**Goal:** Return CPU at the configured bound even when a worker is still inside torch.\
**Files:** Modify `$A/kokoro_adapter.py` (194–249) and `$S/adapters/test_kokoro_adapter_mock.py`.\
**Interface:** Keep `KokoroAdapter(config)` synchronous. Extract the nested probe as module-private `_probe_devices() -> tuple[bool, bool]`, retaining its test-mode checks.\
**Success criteria:** CPU bypasses the probe; normal CUDA/MPS preference and fallback remain unchanged; a late success cannot overwrite CPU.

- [x] Accept finite positive timeouts within threading.TIMEOUT_MAX; invalid, nonpositive, nonfinite or overflowing values use 2 seconds. Explicit config takes precedence over environment. Test invalid settings without waiting for the default. A hung thread can still delay interpreter shutdown; the timeout bounds the probe wait only.
- [x] **Red:** Add this constructor regression. Initially patch the module's three test guards to return false and stub `safe_import_torch` with a fake CUDA object whose `is_available` calls the gated probe below. After extraction, patch the probe directly as shown so the permanent test never relies on detecting pytest.

```python
def test_constructor_stops_waiting_for_device_probe(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from tldw_Server_API.app.core.TTS.adapters import kokoro_adapter as k

    entered, release = threading.Event(), threading.Event()
    def probe():
        entered.set()
        assert release.wait(5)
        return True, False
    monkeypatch.setattr(k, "_probe_devices", probe)
    with ThreadPoolExecutor(max_workers=1) as callers:
        pending = callers.submit(k.KokoroAdapter, {
            "kokoro_device": "cuda", "kokoro_device_probe_timeout_sec": 0.05,
        })
        try:
            assert entered.wait(2)
            adapter = pending.result(timeout=0.75)
            assert adapter.device == "cpu"
        finally:
            release.set()
    assert adapter.device == "cpu"
```

- [x] Run `python -m pytest -q "$S/adapters/test_kokoro_adapter_mock.py" -k device_probe`. Require the old context manager to block the caller past the deadline, not an import failure. Add fast success, explicit CPU, probe error and repeated timeout cases.
- [x] **Green:** Replace the executor context manager (its exit joins the worker). Avoid spawning one abandoned thread per retry: guard a single in-flight probe future with a short module-level threading lock, never held during the wait. Reuse only while pending, not as a permanent result cache. Keep the worker independent of adapter state.

```python
# Module globals: _probe_guard = threading.Lock(); _pending_probe = None
def _device_future():
    global _pending_probe
    with _probe_guard:
        if _pending_probe is None or _pending_probe.done():
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                _pending_probe = executor.submit(_probe_devices)
            finally:
                executor.shutdown(wait=False)
        return _pending_probe

# In the existing non-CPU try block:
cuda_avail, mps_avail = _device_future().result(timeout=self.device_probe_timeout_sec)
```

- [x] Preserve timeout handling. Verify two timed-out constructors share one blocked probe and a later constructor probes anew after completion. Drain the test future after releasing it to avoid test-order dependence. The bound covers this wait, not interpreter shutdown or other constructor work. Do not promise a zero-latency async constructor.
- [x] Run `python -m pytest -q "$S/adapters/test_kokoro_adapter_mock.py" "$C" -k kokoro`; expect all selected cases to pass. Apply the commit gate below, then `git commit -m "fix(tts): bound Kokoro device probe waits (TASK-13905)"`.

## Stage 2: Serialize IndexTTS2 inference (TASK-13906, part 1)

**Status:** Complete\
**Goal:** One generation owner across buffered and streaming requests on the same live engine, including during disconnect.\
**Files:** `$T/utils.py` near `tts_model_load_lock`, `$A/index_tts_adapter.py` (253–293, 399–449), `$C`, `$S/adapters/test_index_tts_adapter.py`.\
**Interface:** Add `tts_generation_lock(engine: object) -> asyncio.Lock`. Do not overload model load keys.\
**Success criteria:** No second native call before the first returns and its iterator closes. Another engine may enter concurrently.

- [x] **Red:** In the IndexTTS2 suite reuse its `adapter`, `_reference_request` and gated `infer` from `test_cancel_keeps_references_until_engine_call_returns`. Exercise buffered → buffered, stream → stream and both mixed directions. In `$C`, use the existing `_Gate`, `@CANCEL_MODES` and `_assert_cancelled_call_keeps_the_engine` for task and scope cancellation. For the initial red run, coordinate two requests using events before introducing the helper: the second entry while the first is blocked is the failure. Use this native stub in the IndexTTS2 fixture:

```python
entered, release, overlap = threading.Event(), threading.Event(), threading.Event()
def infer(speaker, text, output, **kwargs):
    if entered.is_set() and not release.is_set():
        overlap.set()
    entered.set()
    assert release.wait(5)
    return 22050, np.zeros(128, dtype=np.int16)
adapter._engine.infer = infer
```

- [x] Run `python -m pytest -q "$S/adapters/test_index_tts_adapter.py" "$C" -k index`. Expect overlapping entry on the old path. For the permanent test assert the second waiter is queued before releasing; for a distinct engine require a second entry **before** release. Test an unstarted stream, explicit early close, failed next and cancelled waiter.
- [x] **Green:** Use the same loop and weak-value lifetime pattern as the existing load registry, in a separate namespace. A strong engine reference must travel with every owner, waiter and in-flight worker. No engine hashability requirement; never key a lock by an ephemeral bound method.

```python
_GENERATION_LOCKS = weakref.WeakValueDictionary()

def tts_generation_lock(engine: object) -> asyncio.Lock:
    key = (asyncio.get_running_loop(), id(engine))
    lock = _GENERATION_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _GENERATION_LOCKS[key] = lock
    return lock

# IndexTTS2Adapter.generate, buffered branch
async with hold_tts_engine(tts_generation_lock(engine)) as run:
    result = await run(self._infer_once, engine.infer, request, extras)
```

- [x] Pass the captured engine itself into the lazy stream helper (adjust its signature and direct callers). Build `chunks = self._infer_chunks(engine.infer, request, extras)` on first pull. Replace the old shield/future callback with a **single** owner. Keep the writer's outer finally, existing error translation, and successful final flush; no double close. Keep encoding changes from #4921 if present.

```python
async with hold_tts_engine(tts_generation_lock(engine), close=chunks.close) as run:
    while (chunk := await run(next, chunks, sentinel)) is not sentinel:
        data = self._convert_stream_chunk(chunk, normalizer, writer, stream_sample_rate)
        if data:
            yield data
```

- [x] Add a gate inside the native generator's finally; the second caller must wait even after the last pull until close returns. Check temporary inputs survive a pending read and borrowed emotion files survive cleanup. Confirm no unhandled exception after a late failure.
- [x] Run `python -m pytest -q "$C" "$S/adapters/test_index_tts_adapter.py" "$S/adapters/test_index_tts_eviction.py"`. Expect green. Apply the commit gate; `git commit -m "fix(tts): retain IndexTTS2 generation ownership through close (TASK-13906)"`.

## Stage 3: Share ownership across Qwen3 entry points (TASK-13906, part 2)

**Status:** In Progress — independent work complete; native streaming deferred.\
**Goal:** Use Stage 2’s generation lock for MLX, upstream pipelines and fallback module calls.\
**Files:** `$A/qwen3_runtime_mlx.py` (187–206), `$A/qwen3_tts_adapter.py` (740–747, 975–1237, 1291–1462), `$C`, `$Q`.\
**Interface:** Pass the acquired worker callable as a keyword-only `run` to `_invoke_backend`. Resolve **both** target object and callable when selecting fallback methods.\
**Success criteria:** Both cancel modes cover MLX, pipeline dispatch and a pending pull. Buffered and streamed calls cannot bypass each other, including aliases.

- [x] Rechecked #5326: closed unmerged, superseded by [#5375](https://github.com/rmusser01/tldw_server/pull/5375) at `cc11e75935`. Verified the same contested producer and per-stream lock. User confirmed deferral. MLX and buffered upstream dispatch now serialize by actual engine; buffered clone references and late coroutine results remain owned through cleanup. Reviewed and verified offline: 161 passed, Ruff and Bandit clean.
- [ ] Recheck #5375 and any successor before resuming. If open, defer the contested block. If merged, extend its per-stream owner rather than nesting another lock. If closed without a successor or merge, replace the detached producer with demand-driven pulls. Preserve outer explicit closure for PCM and transcoding. Until then, native streaming can still overlap buffered calls and retirement; do not mark TASK-13906 complete.
- [x] Replace destructive _drop_pipeline and direct shutdown cleanup with identity-based retirement. Share one retirement record across aliases; retain it through queued acquisitions and closer completion. Under the generation lock run the first supported native teardown off-loop exactly once. Test eviction while waiting and after disconnect, duplicate callbacks and replacement under the same key. Assert no early close, stale dispatch or double close.
- [ ] Test eviction during a pending native stream pull and close, including mixed buffered contention. Ensure the selected pipeline is still current after acquisition.
- [x] **Red:** In `$Q` use `fake_qwen_module`, return the same fake backend for both requests, and gate its custom-voice dispatch or first iterator pull. In `$C` use `_qwen3_mlx_runtime` with a preloaded model and gate `_run_generation` (not the loader). For example, given the active runtime and gate:

```python
def blocked_generation(model, **kwargs):
    gate.enter("mlx-generation")
    return np.zeros(128, dtype=np.int16), 24000

runtime._model = object()
runtime._model_id = runtime._resolve_backend_model_id(resolved_model)
monkeypatch.setattr(runtime, "_run_generation", blocked_generation)
async def call():
    return await runtime.generate(request, resolved_model, mode)

await _assert_cancelled_call_keeps_the_engine(
    call, gate, lock=lambda: tts_utils.tts_generation_lock(runtime._model),
    via_anyio_scope=via_anyio_scope,
)
```

- [ ] Run `python -m pytest -q "$C" "$Q" -k qwen`. Require overlap or early cleanup on the original paths. Test two model aliases returning one pipeline, two independent pipelines, a shared fallback module, and buffered/stream contention. Confirm no lock is acquired while merely creating an idle stream.
- [x] **Green:** Keep strong references to the selected object. For MLX wrap only the native call, leaving response conversion and existing exceptions intact.

```python
async with hold_tts_engine(tts_generation_lock(model)) as run:
    pcm_audio, sample_rate = await run(
        self._run_generation, model, text=request.text,
        speaker=speaker, language=language, speed=request.speed,
    )
```

- [ ] For each upstream method candidate retain the **winning** pipeline or module as `owner`, not necessarily `pipeline or module`. Wrap dispatch, synchronous iterator creation, pulls and finalization once. Preserve the coroutine, async-generator, sync-returning-awaitable and scalar/array return branches; never turn bytes or an ndarray into a stream of individual elements.

```python
# Inside _invoke_backend(fn, kwargs, *, run)
if inspect.isasyncgenfunction(fn):
    return fn(**kwargs)
if inspect.iscoroutinefunction(fn):
    return await fn(**kwargs)
# For stream factories, capture_result writes the invocation-local stream_obj
# inside the worker before returning. Buffered dispatch can use run(fn, **kwargs).
def dispatch():
    result = fn(**kwargs)
    capture_result(result)
    return result
value = await run(dispatch)
return await value if inspect.isawaitable(value) else value
```

- [ ] Keep the existing caller-side finally for files created **before** ownership transfers, including cancellation waiting for a lock. On acquisition transfer only an owned path, never a borrowed reference. Initialize the following variables per invocation; the buffered path uses the same closer without an iterator. Ensure synchronous factory results that arrive after cancellation are recorded inside the worker for cleanup before unlocking.

```python
iterator = stream_obj = owned_path = None
def capture_result(result):
    nonlocal stream_obj
    stream_obj = result

def finish():
    try:
        source = iterator if iterator is not None else stream_obj
        close = getattr(source, "close", None)
        if callable(close):
            close()
    finally:
        if owned_path is not None:
            Path(owned_path).unlink(missing_ok=True)

async with hold_tts_engine(tts_generation_lock(owner), close=finish) as run:
    owned_path, cleanup_path = cleanup_path, None
    # Synchronous iterable branch after dispatch; guard iter() as well as next().
    def pull():
        nonlocal iterator
        if iterator is None:
            iterator = iter(stream_obj)
        return next(iterator, done)
    done = object()
    while (frame := await run(pull)) is not done and frame is not None:
        if isinstance(frame, Exception):
            raise frame
        yield self._coerce_audio_output(frame)
```

- [ ] In the async branch explicitly await `aclose()` when supported under an AnyIO shield before unlocking; verify repeated cancellation does not leak the stream. For chunked text take ownership at the leaf dispatch, not again around `_generate_pcm`. Check early close, late worker errors, stalled consumer, no prefetch, cancelled waiter cleanup, and a successful retry with both cancellation modes.
- [ ] Pass capture_result explicitly to _invoke_backend for streams. Gate a factory returning after disconnect: prove zero pulls, one close before unlink and unlock, and no leaked coroutine. If it returns an async-only resource, transfer to a retained loop cleanup task that awaits aclose before releasing ownership (extend the helper with an async closer and both cancellation-mode tests); never await async cleanup in a worker or rely on shielding the disconnected caller alone.
- [ ] Run `python -m pytest -q "$Q" "$C" "$S/adapters/test_index_tts_adapter.py"`. Expect green including #5326 regressions if landed. Apply commit gate; `git commit -m "fix(tts): serialize Qwen3 calls by live backend (TASK-13906)"`.

## Stage 4: Offload Dia and Higgs initialization (TASK-13908, part 1)

**Status:** Complete\
**Review:** Both adapters invalidate in-flight builds on close and recheck identity after registration. Offline verification: 156 targeted tests and 250 combined tests passed. #4923 and #4991 remain open; reconcile their registration and Dia model changes before integration.\
**Goal:** Keep the loop responsive throughout both cold starts and serialize retries for the same model across instances.\
**Files:** `$A/dia_adapter.py` (173–280), `$A/higgs_adapter.py` (180–263), `$C`, `$S/adapters/test_dia_adapter_mock.py`, `$S/adapters/test_higgs_adapter_mock.py`, `$S/adapters/test_higgs_adapter_integration_stub.py`.\
**Interface:** Private synchronous builders take captured configuration and return complete resources. Keep asynchronous initialization and registration signatures.\
**Success criteria:** A cancelled loader never publishes or registers a late result. Same-key retries wait for the worker; unrelated keys run independently.

- [x] Recheck #4923 and #4991. In `$C` add `dia-processor`, `dia-weights`, `higgs-engine` and `higgs-mps-tokenizer` cases to `_NEW_INSTANCE_LOADS`. Each factory accepts (monkeypatch, tmp_path, gate), installs fake dependencies from the adapter tests, and returns a zero-argument function creating a **fresh** adapter and calling ensure_initialized each time. Provide local files and sufficient memory. Gate only the selected operation; use the following inside each factory, capturing loop_thread on the test loop:

```python
loop_thread = threading.get_ident()
def blocked_factory(*args, **kwargs):
    assert threading.get_ident() != loop_thread
    gate.enter(case_name)
    return fake_resource
```

- [x] Run `python -m pytest -q "$C" -k 'new_adapter_instance and (dia or higgs)'`. Confirm failures come from synchronous execution, not missing mocks. The existing matrix checks both cancellation modes. Add a heartbeat scheduled while the worker is gated, a different-path control and assertions on the abandoned instance after release.
- [x] Extract Dia processor, weights, device transfer and eval from _load_dia_model. Extract HiggsAudioServeEngine construction and MPS CPU tokenizer setup together, including dependent fields. Keep dependency errors, file checks, memory and auto-download policy intact. Use the registered model identity, not adapter identity. Example Dia shape:

```python
model_key = str(self.model_path)
async with hold_tts_engine(tts_model_load_lock(self.provider_key, model_key)) as run:
    processor, model = await run(_build_dia, model_key, self.device)
    self.processor, self.model = processor, model
```

- [x] Include any additional loader options in captured arguments. Keep async registration on the event loop after success only. Preserve active-engine pinning and stale-registration checks if #4923 lands. Verify failure followed by retry, and cancellation followed by a late exception with no stale state.
- [x] Run `python -m pytest -q "$C" "$S/adapters/test_dia_adapter_mock.py" "$S/adapters/test_higgs_adapter_mock.py" "$S/adapters/test_higgs_adapter_integration_stub.py"`. Apply commit gate; `git commit -m "fix(tts): offload and serialize Dia and Higgs loads (TASK-13908)"`.

## Stage 5: Protect lazy loading and downloads (TASK-13908, part 2)

**Status:** Complete\
**Goal:** Offload Chatterbox lazy initialization and VibeVoice snapshot, load and warmup without deadlocking variant switches.\
**Files:** `$A/chatterbox_adapter.py` (622, 1353–1464), `$A/vibevoice_adapter.py` (354–650, 964, 1345–1378), `$C`, `$S/adapters/test_chatterbox_adapter_mock.py`, `$S/adapters/test_vibevoice_adapter_mock.py`, `$S/test_vibevoice_adapter_unit.py`, `$S/test_vibevoice_generation_controls.py`.\
**Review:** #4981 (reference decoding), #4921 (stream writers) and #4946 (realtime) remain independent. Added `$S/test_tts_model_registration.py` coverage using real reload and registration. The broader registry suite identified a separate Stage 3 same-name retirement regression.\
**Interface:** Preserve _get_model, _get_vc_model, initialize and variant reload contracts. Split synchronous download and runtime assembly from loop-owned publication.\
**Success criteria:** All four families and every VibeVoice load path pass both cancellation modes. No worker mutates a cancelled instance. Cache hits do not load again.

- [x] Extend the Stage 4 matrix with Chatterbox multi, turbo, en and vc (call the lazy getter on a new initialized stub each time), VibeVoice torch import, snapshot, processor, each of three weight branches and optional warmup. Force branch selection explicitly. For snapshot cancellation fail the abandoned download without populating the cache, so the second caller must also enter. Separately verify a valid cache hit skips download.
- [x] Run `python -m pytest -q "$C" -k 'new_adapter_instance and (chatterbox or vibevoice)'`. Require red at the intended operation. Reuse the thread assertion and heartbeat. Add same-instance simultaneous getter tests and a bounded variant-switch test through generation.
- [x] For Chatterbox use the existing family/device registration identity. Recheck the cache inside the lock. Move imports, _load_chatterbox_runtime and watermark configuration into the worker. Example for a selected cache slot:

```python
tags = {ChatterboxModelFamily.MULTILINGUAL: "multi",
        ChatterboxModelFamily.STANDARD: "en", ChatterboxModelFamily.TURBO: "turbo"}
tag = "vc" if voice_conversion else tags[family]
slot = f"model_{tag}"
key = f"{tag}:{self.device}"  # pass unchanged to registration; assert all four keys
async with hold_tts_engine(tts_model_load_lock(self.provider_key, key)) as run:
    model = getattr(self, slot)
    if model is None:
        model = await run(build_runtime, self.device)
        setattr(self, slot, model)
```

- [x] Preserve sample rate, conditional cleanup and one registration per new Chatterbox resource. Assert registration and lock keys agree for each family.
- [x] VibeVoice: separate an explicit local path from managed snapshots. Validate local files offline; never overwrite an operator directory. For managed downloads use a dedicated subdirectory under the canonical model root keyed by a SHA-256 digest of the JSON tuple (repo, revision, variant). Require an atomically published matching completion record and required files; do not silently adopt ambiguous legacy files. Support legacy installs via explicit local path. Test mismatched revision, variant, partial download, offline mode and equivalent path aliases. Do not mutate model_path on a cache check.
- [x] Capture immutable load options from the requested variant. Under the destination lock revalidate, enforce download policy, then snapshot and validate before marking complete. Load only the resolved validated directory. Never allow a failed snapshot to fall through to remote from_pretrained.

```python
async with hold_tts_engine(tts_model_load_lock(self.provider_key, f"download:{destination}")) as run:
    path = await run(resolve_snapshot, snapshot_options)
load_key = f"{variant}:{Path(path).resolve()}"
async with hold_tts_engine(tts_model_load_lock(self.provider_key, load_key)) as run:
    runtime = await run(_build_vibevoice, make_load_options(variant, path))
    self._publish_runtime(runtime)  # commit variant, configuration and resources together
```

- [x] Reload under existing state ownership. If memory requires releasing the old model first, invalidate readiness before cleanup; on failure or cancellation leave an explicit empty retryable state. Both _ensure_model_variant and generation must require model AND processor, not variant equality alone. Test cancellation after detach, during load and during registration; retry the same variant and then another, and release the old worker last where keys differ. Verify no stale registration, publication or deadlock.
- [x] Apply the download block only when permitted and needed. Derive load_options from the resolved path. Include processor, quantization, fallback classes, device placement, eval, DDPM configuration and optional warmup in the local runtime before publishing. Preserve best-effort warmup behavior. Do not reacquire _model_state_lock from initialize: generation and _ensure_model_variant can already hold it. Verify cancellation during reload cannot overwrite a later variant. Check #4981 reference decoding separately.
- [x] Run `python -m pytest -q "$C" "$S/adapters/test_chatterbox_adapter_mock.py" "$S/adapters/test_vibevoice_adapter_mock.py" "$S/test_vibevoice_adapter_unit.py" "$S/test_vibevoice_generation_controls.py"`. Apply commit gate; `git commit -m "fix(tts): protect Chatterbox and VibeVoice cold starts (TASK-13908)"`.

## Commit gate for implementation

Stage 5 follow-up: the expanded registry test exposed skipped Qwen3 retirement on same-name replacement. Fixed by tracking the outgoing identity even after replacement. All five offline suites plus registration: 394 passed; reordered cancellation suite: 150 passed. Runtime Ruff and Bandit clean. Native Qwen3 streaming remains deferred to #5375.

- [ ] Review the diff against the task and current PR table. Stage only the slice's files explicitly. Run the affected suites above, then check staged runtime files from the repository root:

```bash
git diff --cached --check
git diff --cached --name-only --diff-filter=ACM -- "$T/*.py" | xargs python -m ruff check
git diff --cached --name-only --diff-filter=ACM -- "$T/*.py" | xargs python -m bandit -q
```

- [ ] Record red/green evidence, security scan results and unresolved overlap via backlog-py task edit --append-notes on the associated task. Stage that task with the slice. Do not close TASK-13906 after only IndexTTS2 or TASK-13908 after only Dia/Higgs.
- [ ] Before handoff rerun all five stage suites together on the final base, repeat the cancellation matrix, and check for pending-task, unobserved-exception or leaked-file warnings. Report exact results, pending PR dependencies and residual limits (native calls are not killable; ownership is local to one loop).
