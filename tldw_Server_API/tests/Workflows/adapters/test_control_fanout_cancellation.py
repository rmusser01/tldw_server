"""map and parallel cancel their other sub-steps when one raises, and a cancelled sub-step stops its work (TASK-13863)."""

import asyncio
import contextlib
import functools
import sqlite3
import sys
from unittest.mock import MagicMock, call, patch

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.exceptions import AdapterError, LLMQuotaExceededError
from tldw_Server_API.app.core.Workflows import subprocess_utils
from tldw_Server_API.app.core.Workflows.adapters.control import flow
from tldw_Server_API.app.core.Workflows.adapters.media import ingest
from tldw_Server_API.app.core.Workflows.engine import RunMode, WorkflowEngine
from tldw_Server_API.app.core.Workflows.subprocess_utils import SubprocessTask

pytestmark = pytest.mark.unit


def _refusal() -> LLMQuotaExceededError:
    return LLMQuotaExceededError(
        category="llm_tokens_month", current=0, limit=0, message="Monthly LLM token limit reached", retry_after=60
    )


def _upstream_failure() -> HTTPException:
    return HTTPException(status_code=500, detail="upstream failed")


def _recording_substep(log: list[tuple[str, int]], error: Exception, release: asyncio.Event):
    """Sub-step 0 raises ``error`` at its first await; every other one waits for ``release``. ``log`` says what each did."""

    async def substep(config, context):
        n = context.get("item", config.get("n"))
        log.append(("started", n))
        if n == 0:
            await asyncio.sleep(0)
            raise error
        try:
            await release.wait()
        except asyncio.CancelledError:
            log.append(("cancelled", n))
            raise
        log.append(("finished", n))
        return {"text": str(n)}

    return substep


async def _run_then_release(log: list[tuple[str, int]], error: Exception, release: asyncio.Event, call_step) -> Exception:
    """Run the step, mark when it raised, then release any sibling still waiting and let it run.

    The 5 s bound only matters on dev, where a parallel step without fail_fast waits for its siblings,
    and they wait for this release.
    """
    with pytest.raises(type(error)) as raised:
        await asyncio.wait_for(call_step(), timeout=5)
    log.append(("step_raised", -1))
    release.set()
    for _ in range(20):
        await asyncio.sleep(0)
    return raised.value


def _ran_after_the_step_raised(log: list[tuple[str, int]]) -> list[int]:
    """Siblings that finished, or were still being cancelled, after the step had raised."""
    raised_at = log.index(("step_raised", -1))
    return [n for kind, n in log[raised_at:] if kind in {"finished", "cancelled"}]


def _never_started(log: list[tuple[str, int]], total: int) -> list[int]:
    started = {n for kind, n in log if kind == "started"}
    return [n for n in range(total) if n not in started]


async def test_map_cancels_the_other_items_when_one_raises() -> None:
    """On dev, items 1-5 finished after the step had raised."""
    log: list[tuple[str, int]] = []
    error, release = _refusal(), asyncio.Event()
    config = {"items": [0, 1, 2, 3, 4, 5], "step": {"type": "summarize", "config": {}}, "concurrency": 2}

    with patch.object(flow, "get_adapter", return_value=_recording_substep(log, error, release)):
        raised = await _run_then_release(log, error, release, lambda: flow.run_map_adapter(config, {}))

    assert raised is error
    assert _ran_after_the_step_raised(log) == []
    # Item 2 takes the slot item 0 frees and is cancelled at its first await; 3-5 never start.
    assert _never_started(log, 6) == [3, 4, 5]


@pytest.mark.parametrize("error", [_refusal(), _upstream_failure()], ids=["llm_quota_refusal", "http_500"])
async def test_parallel_with_fail_fast_cancels_the_other_steps_when_one_raises(error: Exception) -> None:
    """On dev, steps 1-3 finished after the step had raised."""
    log: list[tuple[str, int]] = []
    release = asyncio.Event()
    config = {
        "steps": [{"type": "summarize", "config": {"n": n}} for n in range(4)],
        "max_concurrency": 2,
        "fail_fast": True,
    }

    with patch.object(flow, "get_adapter", return_value=_recording_substep(log, error, release)):
        raised = await _run_then_release(log, error, release, lambda: flow.run_parallel_adapter(config, {}))

    assert raised is error
    assert _ran_after_the_step_raised(log) == []
    assert _never_started(log, 4) == [3]


async def test_parallel_without_fail_fast_stops_the_other_steps_on_a_quota_refusal() -> None:
    """The refusal fails the step (TASK-13638); on dev the step waited for its siblings, so wait_for timed out."""
    log: list[tuple[str, int]] = []
    error, release = _refusal(), asyncio.Event()
    config = {"steps": [{"type": "summarize", "config": {"n": n}} for n in range(4)], "max_concurrency": 2}

    with patch.object(flow, "get_adapter", return_value=_recording_substep(log, error, release)):
        raised = await _run_then_release(log, error, release, lambda: flow.run_parallel_adapter(config, {}))

    assert raised is error
    assert _ran_after_the_step_raised(log) == []
    assert _never_started(log, 4) == [3]


async def test_parallel_without_fail_fast_collects_every_other_error() -> None:
    """A sub-step error outside the noncritical tuple is collected too; on dev it was dropped as None."""

    async def substep(config, _context):
        if config["n"] == 0:
            raise AdapterError("boom")
        if config["n"] == 1:
            raise _upstream_failure()
        return {"text": "ok"}

    config = {"steps": [{"type": "summarize", "config": {"n": n}} for n in range(3)]}
    with patch.object(flow, "get_adapter", return_value=substep):
        result = await flow.run_parallel_adapter(config, {})

    assert result["results"] == [{"error": "parallel_step_error"}, {"error": "parallel_step_error"}, {"text": "ok"}]
    assert result["errors"] is None


async def test_parallel_without_fail_fast_collects_a_sub_step_that_raises_cancelled_error() -> None:
    """A sub-step's own CancelledError is an error to collect; only the step's own cancellation stops the step."""

    async def substep(config, _context):
        if config["n"] == 0:
            raise asyncio.CancelledError()
        return {"text": "ok"}

    config = {"steps": [{"type": "summarize", "config": {"n": n}} for n in range(3)]}
    with patch.object(flow, "get_adapter", return_value=substep):
        result = await flow.run_parallel_adapter(config, {})

    assert result["results"] == [{"error": "parallel_step_error"}, {"text": "ok"}, {"text": "ok"}]


async def test_a_map_step_that_times_out_leaves_no_item_running() -> None:
    """The engine's step timeout cancels the step, and every item stops before it raises (dev's gather did this too)."""
    log: list[tuple[str, int]] = []
    release = asyncio.Event()  # never set: the items run until they are cancelled
    config = {"items": [1, 2, 3, 4], "step": {"type": "summarize", "config": {}}, "concurrency": 2}

    with patch.object(flow, "get_adapter", return_value=_recording_substep(log, _refusal(), release)):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(flow.run_map_adapter(config, {}), timeout=0.05)
        log.append(("step_raised", -1))
        for _ in range(20):
            await asyncio.sleep(0)

    assert _ran_after_the_step_raised(log) == []
    assert sorted(n for kind, n in log if kind == "cancelled") == [1, 2]


async def test_a_cancelled_media_ingest_terminates_its_download(tmp_path, monkeypatch) -> None:
    """Cancelled mid-poll, because a sibling failed or the step timed out, the step stops yt-dlp; on dev nothing did."""
    monkeypatch.setenv("WORKFLOWS_TMP", str(tmp_path))
    started = asyncio.Event()
    download = SubprocessTask(
        cmd=["yt-dlp"], workdir=tmp_path, stdout_path=tmp_path / "stdout.log", stderr_path=tmp_path / "stderr.log",
        pid=4242, pgid=4242,
    )

    def fake_start_process(_cmd, workdir, log_dir):
        started.set()
        return download

    terminate = MagicMock(return_value=(True, False))
    config = {"sources": [{"uri": "https://media.example.com/clip"}], "timeout_seconds": 60}
    with patch.object(ingest, "is_test_mode", return_value=False), patch.object(
        ingest, "is_url_allowed_for_tenant", return_value=True
    ), patch.object(ingest, "start_process", side_effect=fake_start_process), patch.object(
        ingest, "terminate_process", terminate
    ):
        step = asyncio.create_task(ingest.run_media_ingest_adapter(config, {"tenant_id": "default"}))
        await started.wait()  # the adapter is now in its poll's sleep
        step.cancel()
        with pytest.raises(asyncio.CancelledError):
            await step

    assert terminate.call_args_list == [call(download)]


async def _ingest_until_terminated(tmp_path, monkeypatch, *, timeout_seconds, is_cancelled):
    """Run media_ingest on a download that never exits; return its result and, per terminate, whether it ran on the loop."""
    monkeypatch.setenv("WORKFLOWS_TMP", str(tmp_path))
    download = SubprocessTask(
        cmd=["yt-dlp"], workdir=tmp_path, stdout_path=tmp_path / "stdout.log", stderr_path=tmp_path / "stderr.log",
        pid=4242, pgid=4242,
    )
    on_loop: list[bool] = []

    def terminate(_task, grace_ms=5000):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)  # a worker thread: its grace's sleep does not stall the event loop
        else:
            on_loop.append(True)
        return True, False

    config = {"sources": [{"uri": "https://media.example.com/clip"}], "timeout_seconds": timeout_seconds}
    context = {"tenant_id": "default", "is_cancelled": is_cancelled}
    with patch.object(ingest, "is_test_mode", return_value=False), patch.object(
        ingest, "is_url_allowed_for_tenant", return_value=True
    ), patch.object(ingest, "start_process", return_value=download), patch.object(ingest, "terminate_process", terminate):
        try:
            result = await ingest.run_media_ingest_adapter(config, context)
        except sqlite3.OperationalError as exc:
            result = exc
    return result, on_loop


async def test_a_cancelled_download_is_terminated_off_the_event_loop(tmp_path, monkeypatch) -> None:
    """The run's cancel seen by the poll: terminate_process sleeps a 5 s grace, on dev on the event loop (TASK-13920)."""
    result, on_loop = await _ingest_until_terminated(tmp_path, monkeypatch, timeout_seconds=60, is_cancelled=lambda: True)

    assert (result, on_loop) == ({"__status__": "cancelled"}, [False])


async def test_a_download_past_its_timeout_is_terminated_off_the_event_loop(tmp_path, monkeypatch) -> None:
    """timeout_seconds 0.5 is int()-ed to 0, so the poll ends at once with the download still running (TASK-13920)."""
    result, on_loop = await _ingest_until_terminated(tmp_path, monkeypatch, timeout_seconds=0.5, is_cancelled=lambda: False)

    assert ([entry["status"] for entry in result["metadata"]], on_loop) == (["timeout"], [False])


async def test_a_cancel_check_that_raises_terminates_the_download(tmp_path, monkeypatch) -> None:
    """The engine's check reads the database: on dev its error left yt-dlp running (TASK-13920, review of #3308)."""

    def locked() -> bool:
        raise sqlite3.OperationalError("database is locked")

    result, on_loop = await _ingest_until_terminated(tmp_path, monkeypatch, timeout_seconds=60, is_cancelled=locked)

    assert (type(result), on_loop) == (sqlite3.OperationalError, [False])


async def test_a_map_item_that_raises_runs_once_and_fails_the_step() -> None:
    """On dev the tracing fallback ran the item again before the step failed: calls == [0, 0] (TASK-13886)."""
    calls: list[int] = []
    error = RuntimeError("webhook failed")

    async def substep(_config, context):
        calls.append(context["item"])
        raise error

    with patch.object(flow, "get_adapter", return_value=substep):
        with pytest.raises(RuntimeError) as raised:
            await flow.run_map_adapter({"items": [0], "step": {"type": "summarize", "config": {}}}, {})

    assert raised.value is error
    assert calls == [0]


async def test_a_map_item_still_runs_once_when_its_tracing_span_fails() -> None:
    """A span that fails to open costs the item its trace, not its run (TASK-13886)."""
    calls: list[int] = []

    async def substep(_config, context):
        calls.append(context["item"])
        return {"text": str(context["item"])}

    @contextlib.asynccontextmanager
    async def broken_span(*_args, **_kwargs):
        raise RuntimeError("tracer unavailable")
        yield  # pragma: no cover - never reached

    with patch.object(flow, "get_adapter", return_value=substep), patch.object(flow, "_start_span", broken_span):
        result = await flow.run_map_adapter({"items": [0], "step": {"type": "summarize", "config": {}}}, {})

    assert result == {"results": [{"text": "0"}], "count": 1}
    assert calls == [0]


_SOURCES = [{"uri": "https://media.example.com/clip"}]  # never fetched: start_process is replaced


@contextlib.contextmanager
def _fake_yt_dlp(script: str):
    """Run ``script`` (Python, in the step directory) in place of yt-dlp; yield the downloads it started."""
    started: list[SubprocessTask] = []

    def start(_cmd, workdir, log_dir):
        started.append(subprocess_utils.start_process([sys.executable, "-c", script], workdir, log_dir))
        return started[-1]

    with patch.object(ingest, "is_test_mode", return_value=False), patch.object(
        ingest, "is_url_allowed_for_tenant", return_value=True
    ), patch.object(ingest, "start_process", side_effect=start):
        yield started


async def _ingest_with_fake_yt_dlp(script: str, timeout_seconds: int, context=None) -> tuple[dict, SubprocessTask]:
    """Run the media_ingest adapter itself with ``script`` in place of yt-dlp."""
    config = {"sources": _SOURCES, "timeout_seconds": timeout_seconds}
    with _fake_yt_dlp(script) as started:
        result = await ingest.run_media_ingest_adapter(config, context or {"tenant_id": "default"})
    return result, started[0]


def _stop(download: SubprocessTask) -> bool:
    """Kill the download if it is still running (dev leaves it), and say whether it was there to kill."""
    proc = download.proc
    if proc is None:
        raise ValueError("Download fixture has no owned process")
    was_running = proc.poll() is None
    if was_running:
        proc.kill()
        proc.wait(timeout=5)
    return was_running


async def test_media_ingest_returns_only_after_yt_dlp_has_exited(tmp_path, monkeypatch) -> None:
    """On dev it returned as soon as yt-dlp's .part file appeared, with the download still running (TASK-13887)."""
    monkeypatch.setenv("WORKFLOWS_TMP", str(tmp_path))
    script = (
        "import pathlib, time\n"
        "pathlib.Path('clip.mp4.part').write_bytes(b'x')\n"
        "time.sleep(1)\n"
        "pathlib.Path('clip.mp4.part').rename('clip.mp4')\n"
    )

    result, download = await _ingest_with_fake_yt_dlp(script, timeout_seconds=30)
    files = sorted(path.name for path in download.workdir.glob("*.*"))
    was_running = _stop(download)

    assert [entry["status"] for entry in result["metadata"]] == ["downloaded"]
    assert files == ["clip.mp4"]
    assert was_running is False


async def test_media_ingest_reports_a_download_that_yt_dlp_failed(tmp_path, monkeypatch) -> None:
    """yt-dlp exited with an error and wrote nothing; on dev the poll waited out the step's timeout instead."""
    monkeypatch.setenv("WORKFLOWS_TMP", str(tmp_path))

    result, download = await _ingest_with_fake_yt_dlp("raise SystemExit(1)", timeout_seconds=2)
    _stop(download)

    assert [(entry["status"], entry.get("returncode")) for entry in result["metadata"]] == [("download_failed", 1)]


@pytest.mark.parametrize("delay", [0, 0.6], ids=["exits_at_once", "exits_after_two_polls"])
async def test_media_ingest_whose_run_was_cancelled_reports_cancelled(tmp_path, monkeypatch, delay) -> None:
    """engine.cancel() kills the download, so yt-dlp exits -15 before the poll sees the cancel: a cancel, not a failure.

    The cancel shows only once the poll itself has seen yt-dlp exit (Popen.returncode is set by its poll()), so only
    the check after the exit can see it, however long the fake takes to start (clean review M2).
    """
    monkeypatch.setenv("WORKFLOWS_TMP", str(tmp_path))
    killed_by_the_cancel = f"import os, signal, time\ntime.sleep({delay})\nos.kill(os.getpid(), signal.SIGTERM)\n"

    with _fake_yt_dlp(killed_by_the_cancel) as started:

        def cancelled_once_the_poll_saw_the_exit() -> bool:
            return bool(started) and started[0].proc.returncode is not None

        context = {"tenant_id": "default", "is_cancelled": cancelled_once_the_poll_saw_the_exit}
        result = await ingest.run_media_ingest_adapter({"sources": _SOURCES, "timeout_seconds": 30}, context)
    _stop(started[0])

    assert result == {"__status__": "cancelled"}


async def test_a_download_that_outlasts_the_steps_timeout_fails_the_step(tmp_path, monkeypatch) -> None:
    """The step's timeout_seconds is the download's budget; on dev the run 'succeeded' at the .part file (TASK-13887)."""
    monkeypatch.setenv("WORKFLOWS_TMP", str(tmp_path))
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    step = {
        "id": "ingest",
        "type": "media_ingest",
        # The step's budget, the engine's wait_for. Dev's poll must get to see the .part file within it, so the
        # adapter registry is loaded before the run (below): its one-off imports took 1.1-5.2 s, by machine load.
        "timeout_seconds": 3,
        "config": {"sources": _SOURCES, "timeout_seconds": 60},  # a larger adapter budget cannot extend it
    }
    db.create_run(
        run_id="run",
        tenant_id="default",
        user_id="1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={"name": "run", "version": 1, "steps": [step]},
    )
    slow_download = "import pathlib, time\npathlib.Path('clip.mp4.part').write_bytes(b'x')\ntime.sleep(30)\n"
    quick_terminate = functools.partial(subprocess_utils.terminate_process, grace_ms=100)  # the real grace is 5 s
    assert flow.get_adapter("media_ingest") is ingest.run_media_ingest_adapter  # loads the registry outside the budget

    with _fake_yt_dlp(slow_download) as started, patch.object(ingest, "terminate_process", quick_terminate):
        await asyncio.wait_for(WorkflowEngine(db).start_run("run", RunMode.SYNC), timeout=30)
    try:
        run = db.get_run("run")
        assert (run.status, run.error) == ("failed", "")
        assert [event["event_type"] for event in db.get_events("run")][-3:] == ["step_timeout", "step_failed", "run_failed"]
        assert sorted(path.name for path in started[0].workdir.glob("*.*")) == ["clip.mp4.part"]  # yt-dlp never finished
        assert started[0].proc.poll() is not None  # the download was stopped, not left running
    finally:
        _stop(started[0])
