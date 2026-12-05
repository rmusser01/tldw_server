# Streaming fixture boundary repair implementation plan

**Task:** TASK-13260.278.18.83.139
**Goal:** Repair the test-owned legacy Parakeet double and prevent external VAD model/cache access while retaining the actual enabled-VAD WebSocket pipeline.
**Architecture:** Keep the handler, decoder, real Silero detector, original audio bytes, transcriber selection and existing verdicts. A scoped fixture owns a known hub backend and returns `(None, None)` only at the canonical VAD loader; latched lower-boundary tripwires make swallowed model/cache attempts fatal at teardown. Capture the concrete legacy transcriber type before patching its constructor and constrain the double to that interface.
**Spec:** Root-approved Task139 instructions and its canonical acceptance criteria; the original Windows receipt is supplied by root and is not downloaded or replayed.
**Tech stack:** Existing Python 3.12 APPENV, pytest/asyncio/mock/timeout, NumPy, unittest.mock; existing Python 3.11 static environment.
**ADR check:** ADR required: no. This fixture-only repair creates no production, persistence, provider or platform rule. Existing Docs/ADR/059-backlog-py-task-editor-cutover.md and Docs/ADR/084-backlog-task-ids-unique-checked-on-every-pr.md govern task handling.

## Global constraints

- Own only `tldw_Server_API/tests/Media_Ingestion_Modification/test_streaming_transcription.py`, this plan and the official Task139 record. Root owns publication.
- Preserve every original assertion, marker, admission rule and budget; preserve `b'audiochunk'`, enabled VAD and real fail-open detector/handler behavior.
- No local listener/server/browser/model/PG/Docker start, model/cache reads, dependency install, network, Git/index mutation, log/artifact reread or exports.
- Use APPENV plus the existing approved FastAPI overlay, private platform TMPDIR paths, explicit plugin admission, offline/no-Docker/no-listener profile and original 300-second/thread timeout.
- Review all four handler cases. The case named server integration uses only `_UnifiedDummyWebSocket` in process; run it only under that source-proven boundary. Do not run the unsafe whole VAD-neighbor module.
- Retain full tool launch/completion results in session RAM before displaying summaries; distinguish local proof from still-open native owner/publication qualification.

## Stage 1: Bind source and static baseline
**Goal:** Associate the exact original failure and permitted scope before edits.
**Success Criteria:** Official Task139 read; original source/hash/assertion inventory and individual static exits saved; source proof establishes canonical VAD and optional iterator boundaries.
**Tests:** Read-only source analysis; Ruff, Black check and raw ignore-nosec Bandit on the original full test module.
**Status:** Complete

- [x] Task139 was created/In Progress by root before any source edit.
- [x] Original module: 30,929 bytes, SHA256 `1a44b623a8096cea4baba822be8920bb01d762b2bf7c5e2330370181e4f2d923`; all 55 original assertion ASTs retained for comparison.
- [x] Baseline: Ruff exit1/36 diagnostics; Black check exit1/inherited formatting drift; Bandit exit1/55 LOW B101 assertion findings, zero medium/high/errors/suppressions.
- [x] Root supplied original Win312 log corroboration: async-for received a coroutine; real torch-hub VAD load also succeeded. No new receipt read.

## Stage 2: Reproduce safely before fixing the interface
**Goal:** Observe the unchanged unrestricted mock fail with all model/cache access blocked.
**Success Criteria:** Scoped canonical VAD loader returns `(None, None)`; a latched fatal guard protects lower model/import/cache boundaries and a known local ConfigParser prevents ambient ONNX selection. Original handler test fails at the original process assertion without external access.
**Tests:** Exact `TestStreamingTranscription::test_websocket_handler`, original mock and original assertions; original 300/thread admission/profile.
**Status:** Complete

- [x] Add only the isolation fixture and request it in the four handler cases.
- [x] Unchanged unrestricted-mock case: one causal failure at original `process_audio_chunk.called`, same async-for coroutine error, 7 warnings, 2.42 seconds, natural exit1. Real detector reports unavailable/fail-open; guard teardown passes. Full launch/completion retained in session RAM (`uat139OriginalMockREDLaunch` / `uat139OriginalMockREDCompletion`).

## Stage 3: Repair the concrete interface and challenge the verdicts
**Goal:** Fix only the test double and strengthen real pipeline outcomes.
**Success Criteria:** Capture the actual legacy Parakeet type before constructor patching and use a spec-limited double; retain original assertions, verify one awaited chunk equals independently decoded PCM16-to-float32 bytes and require the actual `Test` transcription frame with enabled-VAD fail-open metadata. Disconnect double is also constrained to the real interface. The two explicit stub classes already expose only their implemented interface.
**Tests:** Four complete handler cases; controlled RAM-only reversions for wrong optional-iterator interface, error-only output and swallowed lower-model attempt must fail the real affected test/teardown naturally.
**Status:** Complete

- [x] Replace the unrestricted double with `MagicMock(spec=transcriber_type)` captured before constructor patching in the main and disconnect tests.
- [x] Preserve existing process AsyncMock/initialize/get_full_transcript/cleanup seams and original bytes/assertions. The exact original five PCM16 samples are independently specified as `[30049, 26980, 25455, 30056, 27502]`, normalized to float32 by 32768.
- [x] Verify awaited decoded chunk, actual `Test` transcription and final `Final transcription` frame with `vad_status=fail_open`; the actual constructor config retains `enable_vad=True`, and the canonical VAD loader is called once.
- [x] Three RAM-only negative controls fail naturally: unrestricted interface reinstatement; replacement of all outgoing frames with errors; real canonical loader bypass stopped by the pre-Torch guard and latched teardown despite the handler swallowing initialization failure. The first interface control used compiled AST and misleading linecache display; final-byte replacement of exactly one spec constructor independently re-established the original physical-line failure without compiling a replacement test. No source mutation occurred during controls.

## Stage 4: Complete safe scope and independent publication handoff
**Goal:** Verify the whole source-proven safe module and freeze a reviewable repair.
**Success Criteria:** Full affected safe test module and selected pure VAD fail-open neighbors complete naturally; exact source/assertion preservation and static baseline/current results recorded; root independent review and normal publication recorded before the task's combined acceptance criterion is closed.
**Tests:** Entire affected module after source audit confirms every model load is mocked; only the selected pure missing-loader VAD cases, never the real-model end-to-end VAD neighbor. Full-scope Ruff/Black/Bandit using existing environments; no suppressions or broad formatting cleanup.
**Status:** In Progress

- [x] Record full scope, actual counts/outcomes/natural exits, source hashes and original-assertion preservation.
- [x] Compare current static findings with baseline and fix only newly introduced diagnostics.
- [x] Freeze exact owned paths/hashes and request root independent review; root alone stages/publishes.
- [ ] Keep native Windows/full owner/full CI/model qualification open; remove only this own plan after all declared stages including publication complete.

## Local verification receipts

Full tool launch/final results are retained in session RAM before bounded output. Checkpoints overlap and are not additive.

| Scope | Actual outcome | Natural exit | Duration |
| --- | --- | --- | --- |
| Original main handler with unchanged unrestricted mock, safely isolated VAD | 1 failed, 7 warnings; original process-called assertion and async-for coroutine error | 1 | 2.42s |
| Four affected complete handler cases | 4 passed, 5 warnings | 0 | 2.17s |
| Complete affected module plus two pure missing-loader VAD neighbors | 25 passed, 1 inherited skip, 8 warnings; 26 collected | 0 | 5.91s |
| Final-byte wrong-interface control, exactly one spec constructor replaced in RAM | 1 failed, 7 warnings; original process-called assertion at current line363 and same async-for error | 1 | 5.67s |
| Error-only outgoing-frame control | 1 failed, 5 warnings at the added actual-transcription verdict | 1 | 7.22s |
| Real-loader bypass at canonical seam | Handler passed; 1 teardown error, 5 warnings from latched pre-Torch attempt | 1 | 3.45s |

The full scope consists of 23 passing cases plus one inherited VAD-placeholder skip in the affected module, and two passing neighbors: `test_silero_turn_detector_logs_fail_open` and `test_silero_turn_detector_surfaces_specific_loader_reason`. The unsafe real-model VAD end-to-end neighbor was not selected. No repository skip/filter/timeout was added. The server-named case is in process and starts no server.

The error-frame and real-loader controls ran before import/line-wrapping-only formatting cleanup at source hash `0c768199ba36862474cb281480c4fc5475d2db135d6e539d68b508b8e20deabb`; the final whole scope and replacement-based interface control ran on hash `9c704e403a35d5ee193476f5a8775f04f64c024674d1d002ff32f0b63231b35c` (33,771 bytes). No production file changed. Static comparison proves all 55 original assertion ASTs retained (59 current); reversing only this documented fixture, four fixture arguments, two concrete-double captures/replacements and added verdicts reproduces the entire original module AST exactly.

Static-only Python3.11 final results: Ruff exit1/35 inherited diagnostics versus36 baseline; per-scope diagnostic comparison proves zero new findings and only the former unused `Mock` F401 removed. Black check exit1 retains existing drift, with no formatting difference on changed lines. Raw `--ignore-nosec` Bandit exit1 has59 LOW B101 assertions versus55 baseline, zero medium/high/errors/suppressions/skipped checks. New LOW assertions enforce fatal boundary and actual pipeline outcomes; this is not a zero-finding scan.

The actual full-scope command used the APPENV interpreter after activation and the approved overlay:

```sh
TLDW_TEST_NO_DOCKER=1 AUTO_DOWNLOAD_MODELS=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
HF_HOME="$TMPDIR/task139-full-hf" SENTENCE_TRANSFORMERS_HOME="$TMPDIR/task139-full-st" \
XDG_CACHE_HOME="$TMPDIR/task139-full-cache" TORCH_HOME="$TMPDIR/task139-full-torch" \
OTEL_SDK_DISABLED=true USE_OPENAI_MOCK_SERVER=0 OPENAI_API_KEY=sk-task139-synthetic-offline \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 JOBS_DB_PATH="$TMPDIR/task139-full-jobs.sqlite" \
PYTHONPATH=/private/tmp/uat518-current-fastapi-556vb9if/dependencies:$PWD \
python -m pytest tldw_Server_API/tests/Media_Ingestion_Modification/test_streaming_transcription.py \
tldw_Server_API/tests/Audio/test_ws_vad_turn_detection.py::test_silero_turn_detector_logs_fail_open \
tldw_Server_API/tests/Audio/test_ws_vad_turn_detection.py::test_silero_turn_detector_surfaces_specific_loader_reason \
-p pytest_asyncio.plugin -p pytest_timeout -p pytest_mock -p no:cacheprovider \
--basetemp="$TMPDIR/task139-full-20261203" -q --tb=short -ra
```

Root's independent actual source review is CLEAR on test SHA256 `9c704e403a35d5ee193476f5a8775f04f64c024674d1d002ff32f0b63231b35c`. Root read the full delta and connected real iterator/VAD integration and canonical missing-loader neighbor, independently verified all 55 original assertions retained (59 current), and accepted the concrete interface, fatal latched boundary and stronger real-pipeline verdicts. No production change was made. Proof is retained in session RAM `uat139RootActualSourceReview`.

The inherited pyproject timeout remains300/thread. No application listener, real model/provider, VAD inference, model/cache/download access, browser, Docker or PG qualification is established. Actual new Windows/native full owner, full CI and normal publication remain open at this handoff; the publication-dependent plan stage and combined task acceptance criterion stay open.
