# Native Workflow subprocess fixture portability implementation plan

> **For agentic workers:** Execute the approved bounded design inline with `executing-plans` and `test-driven-development`. Do not delegate further. Root owns independent review, Git, publication and hosted qualification.

**Goal:** Restore the two Workflow cancellation fixtures on Windows while retaining real child ownership and every product cancellation, return-code, file, event and timeout verdict.

**Architecture:** Replace the shell-only audio sentinel with an ordinary Python child at the executable boundary, delegating to the real asyncio spawn and production `run_checked_async`. Use the existing owned `Popen` handle for media teardown, capturing its liveness before cleanup. No production or CI change.

**Tech Stack:** Existing Python 3.12 APPENV, pytest, pytest-asyncio, pytest-timeout and the standard library. Existing static Python 3.11 environment for Ruff, Black and raw Bandit.

**Spec:** The approved bounded design in this chat; existing product contract in `Docs/superpowers/plans/2026-10-22-workflow-substep-cleanup-and-detached-chacha.md` (TASK-13887). Tracking: TASK-13260.278.18.83.169.

## Constraints and evidence

- Own only this plan, the canonical task, `tldw_Server_API/tests/Workflows/adapters/test_audio_subprocess_cancellation.py` and `tldw_Server_API/tests/Workflows/adapters/test_control_fanout_cancellation.py`.
- Preserve the 500 x 10 ms audio readiness poll, 30-second audio child, 120-second production normalization timeout, 3-second engine step budget, 60-second adapter configuration, 30-second outer wait, existing 100 ms test termination grace and 300-second/thread pytest cap.
- Only ordinary bounded stdlib-Python sentinel children are approved. Do not launch actual FFmpeg/yt-dlp, apps, services, browsers, Docker, PostgreSQL, models or SDK runtimes; do not download, access shared model caches, inject diagnostic signals, run GC/instrumentation, mutate Git or create agents/chats/worktrees.
- Root retains the sole consumed original job log: run 47175053907 / job 144555987859, Windows Python 3.12, `product-workflows-adapters-core`, workflow_dispatch attempt 1, ci.yml; 7 failed / 1243 passed / 1 skipped / 282 warnings / 62.97 s. Log: 246471 bytes, 2780 lines, SHA256 `45ee91e5c79e81ae2e8106615d6380e7c2f69a75aecdfa2e15a75f2d1f3331df`. No additional log/artifact/network access.
- Observed: audio's two failures are `DID NOT RAISE CancelledError`; media's five failures are missing `signal.SIGKILL`. Unsupported audio launch is source inference, with no observed WinError193. The timeout finally masks its underlying product verdict. A SIGTERM AccessDenied debug message does not establish another production defect.
- ADR required: no. Test portability preserves existing ownership rules. ADR-059 governs task edits; ADR-006 governs portable security report output.

## Stage 1: Preserve baseline and demonstrate controlled failures

**Goal:** Obtain meaningful red evidence before edits to either test module.
**Success Criteria:** Baseline copies/hashes exist privately; controlled old audio launch refusal fails cancellation, and a private signal binding without SIGKILL exposes media teardown while safety cleanup reaps every owned child.
**Tests:** Original two audio cases with a launcher refusing non-Python commands; original five real-child media cases with a module-local signal binding lacking SIGKILL. No fake cancellation or fake success. Root must approve the exact isolated pytest profile before execution.
**Status:** Complete

- [x] Preserve exact baseline test bytes and raw syntax/Ruff/Black/Bandit reports in `/private/tmp/task169-workflows.nWpuV1`.
- [x] Root approved only the unchanged `_isolate_workflows_daily_ledger` AST; the private profile uses no broader conftest/session hooks, with private paths, offline flags, Docker disabled, explicit asyncio/timeout plugins and the existing 300/thread cap.
- [x] Controlled baseline: exit 1, seven failed / eleven deselected / fifteen warnings / 18.87 s. Audio: two DID NOT RAISE CancelledError; media: five missing SIGKILL errors. Five real Python downloads were reaped with return codes 0, 1, -15, -15 and -15.

## Stage 2: Repair executable and ownership boundaries

**Goal:** Make both fixtures portable without changing product behavior.
**Success Criteria:** Real Python child reaches readiness; real task cancellation reaches production cleanup; lifetime assertions run before fixture cleanup. Media cleanup preserves its pre-cleanup running verdict and uses only its owned handle.
**Tests:** Root-approved seventeen-case local selection and AST adapter-spawn guard; negative no-op `_reap` control fails the audio lifetime assertion and leaves cleanup responsible for the surviving child. The unchanged engine timeout case remains hosted-only.
**Status:** Complete

- [x] Audio: replace the executable shell sentinel with a `.py` sentinel launched using `sys.executable` by a narrowly matched wrapper around saved real `asyncio.create_subprocess_exec`; retain the actual `Process` and PID readiness file. Keep real adapters and `run_checked_async`. Require task pending and child alive before `task.cancel()`, require real `CancelledError`, and assert `Process.returncode is not None` before teardown. Async fixture teardown kills only surviving owned children and awaits them.
- [x] Media: replace PID signaling with this owned-process sequence, keeping its bool meaning and all existing call sites/assertions (the actual helper uses `pytest.fail` for a missing process, preserving the baseline assertion-finding count):

```python
proc = download.proc
if proc is None:
    pytest.fail("The download did not retain its owned child process")
was_running = proc.poll() is None
if was_running:
    proc.kill()
proc.wait()
return was_running
```

- [x] Do not clean `_fake_yt_dlp` on successful context exit before callers observe liveness; that would hide early returns.
- [x] Keep every original metadata/file/return-code/cancel/event/timeout assertion, including the timeout case whose prior finally masked the outcome.

## Stage 3: Qualify the bounded local scope and freeze evidence

**Goal:** Produce honest local behavior and static results, ready for root's independent review.
**Success Criteria:** The root-approved seventeen-case selection from the two modules passes; the no-reap negative control fails for the intended pre-cleanup lifetime assertion; baseline/current static reports and final hashes are recorded with inherited findings kept visible. This is not a full-module or Windows qualification.
**Tests:** Exact seventeen-case selection under the approved isolated profile with `OTEL_SDK_DISABLED=true`; targeted no-op `_reap` negative; baseline/current `compile`, Ruff, Black check and raw Bandit; canonical task normalization check; scoped `git diff --check` (read only).
**Status:** Complete

- [x] Root approved a seventeen-case selection after the first controlled RED exposed broader import effects. Keep the sole registry-loading engine timeout case hosted-only, unchanged in source, with complete hosted ownership still required.
- [x] Run the no-op production `_reap` control in a private plugin: both real child lifetime assertions fail before cleanup; owned cleanup then reaps both children.
- [x] Use APPENV for behavior and syntax, static environment for Ruff/Black/Bandit; compare baseline/current findings rather than suppressing inherited assertions/security findings.
- [x] Record commands, exits, timings, case identities, limitations and private frozen hashes for all four owned files. Stop before committing; root owns review and publication.

## Stage 4: Review and native Windows acceptance (root-owned)

**Goal:** Qualify the final reviewed head in the original native job.
**Success Criteria:** Independent actual/index review and original Windows Python 3.12 shard pass with unchanged policy, admission, assertions and budgets.
**Tests:** Original `product-workflows-adapters-core` Windows Python 3.12 job on the reviewed published head.
**Status:** Not Started

- [ ] Root reviews and publishes through the existing workflow; no commit/publication by this worker.
- [ ] Record hosted result, including any newly exposed timeout failure. Local macOS evidence cannot certify Windows.

## Verification record

Private evidence: `/private/tmp/task169-workflows.nWpuV1`. Baseline syntax and Ruff pass; raw Bandit exits 1 with 32 LOW B101 assertions and zero errors. Single-file Black: audio passes; control has inherited formatting differences. The initial two-file Black invocation attempted a SyncManager listener and was refused by the sandbox; no escalation or listener was started. Single-file Black uses the installed direct reformat path without multiprocessing.

The first isolated behavior preflight stopped before collection because exclusive env selection requires an existing file. The runner now uses an empty private `runtime-env`, never a repository/home `.env`.

Controlled red imported and initialized product Metrics telemetry and emitted an ONNXRuntime import-time telemetry-device warning during registry loading. No ResourceManager/scheduler/model/session start is established. Root explicitly accepted that first run as bounded fixture RED evidence, not a clean native/runtime health proof, and approved only seventeen safe cases plus the real audio negative control afterward. Both later runs use existing `OTEL_SDK_DISABLED=true` in the private child profile. No further local ONNX/model/library startup investigation was performed. No Windows success is claimed, and the masked original timeout outcome remains unproven until the unchanged case executes on the hosted owner.

Current fixture static results: syntax and Ruff pass; separate Black checks pass for both files. Black also normalizes inherited control-file whitespace. Raw Bandit still exits 1 with the same 32 LOW B101 assertions and zero errors (352 baseline LOC, 395 current LOC); no new finding class/count. The private untracked profile separately reports one MEDIUM B102 for the root-approved unchanged house-fixture AST execution; no suppression was added. AST comparison confirms all thirteen control/media test functions and decorators remain identical, covering fifteen parameter cases; audio retains three official functions, with only the two lifetime bodies updated and the adapter spawn guard unchanged. Scoped diff whitespace and canonical backlog normalization checks pass.

### Approved local GREEN

Command (from the repo root):

```sh
TASK169_MODE=green zsh /private/tmp/task169-workflows.nWpuV1/harness/run_pytest.sh green17 \
  tldw_Server_API/tests/Workflows/adapters/test_audio_subprocess_cancellation.py \
  tldw_Server_API/tests/Workflows/adapters/test_control_fanout_cancellation.py \
  -k 'not test_a_download_that_outlasts_the_steps_timeout_fails_the_step' -vv \
  --junitxml=/private/tmp/task169-workflows.nWpuV1/green17/report.xml
```

Actual exit 0: 18 collected / 17 passed / 1 deselected / 3 warnings / 4.20 s, macOS APPENV Python 3.12.13. Original 300-second/thread cap retained. This is a selected local result, not eighteen passes, full-module acceptance or native Windows proof.

Exact selected identities (module paths are under `tldw_Server_API/tests/Workflows/adapters/`):

```text
test_audio_subprocess_cancellation.py::test_a_cancelled_multi_voice_tts_step_kills_its_ffmpeg
test_audio_subprocess_cancellation.py::test_a_cancelled_tts_step_kills_its_ffmpeg
test_audio_subprocess_cancellation.py::test_workflow_adapters_start_commands_only_through_subprocess_utils
test_control_fanout_cancellation.py::test_map_cancels_the_other_items_when_one_raises
test_control_fanout_cancellation.py::test_parallel_with_fail_fast_cancels_the_other_steps_when_one_raises[llm_quota_refusal]
test_control_fanout_cancellation.py::test_parallel_with_fail_fast_cancels_the_other_steps_when_one_raises[http_500]
test_control_fanout_cancellation.py::test_parallel_without_fail_fast_stops_the_other_steps_on_a_quota_refusal
test_control_fanout_cancellation.py::test_parallel_without_fail_fast_collects_every_other_error
test_control_fanout_cancellation.py::test_parallel_without_fail_fast_collects_a_sub_step_that_raises_cancelled_error
test_control_fanout_cancellation.py::test_a_map_step_that_times_out_leaves_no_item_running
test_control_fanout_cancellation.py::test_a_cancelled_media_ingest_terminates_its_download
test_control_fanout_cancellation.py::test_a_map_item_that_raises_runs_once_and_fails_the_step
test_control_fanout_cancellation.py::test_a_map_item_still_runs_once_when_its_tracing_span_fails
test_control_fanout_cancellation.py::test_media_ingest_returns_only_after_yt_dlp_has_exited
test_control_fanout_cancellation.py::test_media_ingest_reports_a_download_that_yt_dlp_failed
test_control_fanout_cancellation.py::test_media_ingest_whose_run_was_cancelled_reports_cancelled[exits_at_once]
test_control_fanout_cancellation.py::test_media_ingest_whose_run_was_cancelled_reports_cancelled[exits_after_two_polls]
```

Sole deselected local identity, unchanged and hosted-only:
`test_control_fanout_cancellation.py::test_a_download_that_outlasts_the_steps_timeout_fails_the_step`.

Green owned-child records: two real audio children reaped (-9, -9); four real media children reaped (natural success 0, explicit failure 1, cancellation -15 and -15). The passing media test samples `was_running` before cleanup; cleanup does not repair its verdict retroactively.

### Real-child negative control

```sh
TASK169_MODE=no_reap zsh /private/tmp/task169-workflows.nWpuV1/harness/run_pytest.sh no-reap-negative \
  tldw_Server_API/tests/Workflows/adapters/test_audio_subprocess_cancellation.py \
  -k 'a_cancelled_multi_voice_tts_step or a_cancelled_tts_step' -vv \
  --junitxml=/private/tmp/task169-workflows.nWpuV1/no-reap-negative/report.xml
```

Actual expected exit 1: three audio cases collected / two failed / one deselected / 0.25 s. Only the two audio cancellation cases run; the unchanged AST adapter-spawn guard is deselected. A private plugin replaces only production `_reap` with a no-op. Both tests fail solely at `assert proc.returncode is not None`, observing the actual child handle's `None` return code before fixture cleanup. Both owned children are then killed/reaped (-9, -9) by fixture teardown; no foreign PID signaling or fabricated cancellation occurs.

The private `local-case-and-child-manifest.json` verifies the full eighteen-case identities against baseline AST and JUnit's seventeen selected cases, the one deselected engine case, the two intended negative failures and non-None post-cleanup return codes for all thirteen children across RED/GREEN/negative runs. It is local evidence only. No full Windows owner or underlying original timeout result is claimed; task and hosted stage stay open for root review/publication and the original complete shard.

Inverse limits: the negative control bypasses `_reap` as a whole and proves that task cancellation alone cannot satisfy either real-child lifetime verdict. It does not separately mutate kill-only/wait-only cleanup, repeated cancellation, other process-creation races, descendants or operating-system failures. Original production cleanup remains real in GREEN. No supplemental protocol fake is substituted for native child proof, and these macOS controls do not certify Windows process semantics.

### Independent-review readiness correction

Root's independent reviewer identified that the child can publish its PID before the saved spawn function returns and the fixture captures its actual handle. The final readiness predicate now requires `len(processes) == 1` before breaking on a nonempty PID file. This is the sole source change after the first freeze: reversing only this predicate restores the earlier audio SHA256 `d92065fa44d2064738738ab1bd33c81a6a88d0c9e6c79fe209e7f1c857259c6e` exactly. The 500 x 10 ms readiness cap, PID/live/pending checks and pre-cleanup lifetime assertion are unchanged.

A private audio-only `delayed_spawn_return` mode launches the same real Python child, observes PID visibility and withholds its factory return for 50 ms within the unchanged readiness cap. Before the correction, both cases fail with `ValueError: not enough values to unpack (expected 1, got 0)` at the handle extraction: expected exit 1, two failed / one AST-guard deselected / 0.53 s. The private safety owner reaps both children. After the correction, the same control passes both cases: exit 0, two passed / one AST-guard deselected / 0.30 s. Both records explicitly show PID publication before factory return, followed by a returned/captured real process and successful reaping.

Fresh relevant official scope on the final audio bytes: exit 0, all three audio cases passed in 0.37 s (`review-audio-green`). Fresh no-op `_reap` negative: expected exit 1, two failures solely from actual `Process.returncode is None` before cleanup / one AST-guard deselected / 0.24 s (`review-no-reap-negative`). All eight owned children across these four review-control runs were reaped (-9); no foreign signals, app startup or complete registry-loading scope was added.

The earlier seventeen-case local result belongs to the pre-review audio candidate. The final correction has fresh audio coverage and unchanged control/media bytes; there is no claim of a fresh final-source seventeen- or eighteen-case run. The complete owner/native qualification and sole engine timeout case stay hosted-only. Fresh syntax/Ruff/Black checks pass, raw repo Bandit remains 32 LOW B101 / zero errors, and the updated private profile remains one disclosed MEDIUM B102 / zero errors. The review freeze and manifest supersede earlier candidate hashes without deleting the historical evidence.
