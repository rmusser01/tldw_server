"""Exercise standalone shutdown with real signals and no external runtime."""

from __future__ import annotations

import asyncio
import contextlib
import os
import runpy
import signal
import subprocess  # nosec B404 -- Starts only this test file in the current Python interpreter.
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.mark.unit
@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signal delivery")
@pytest.mark.parametrize(
    ("phase", "signum"),
    [
        ("idle", signal.SIGTERM),
        ("acquire-error", signal.SIGTERM),
        ("before-claim", signal.SIGTERM),
        ("claiming", signal.SIGTERM),
        ("processing", signal.SIGTERM),
        ("processing", signal.SIGINT),
        ("lock-timeout", signal.SIGTERM),
        ("statement-timeout", signal.SIGTERM),
        ("terminalizing", signal.SIGTERM),
    ],
)
def test_standalone_worker_drains_on_signal(tmp_path: Path, phase: str, signum: signal.Signals) -> None:
    if phase in {"lock-timeout", "statement-timeout"}:
        pytest.importorskip("psycopg")
    result = subprocess.run(  # nosec B603 -- Fixed interpreter and local test script.
        [sys.executable, str(Path(__file__).resolve()), phase, signum.name],
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHON_DOTENV_DISABLED": "1",
            "TEST_MODE": "1",
            "LOGURU_BACKTRACE": "NO",
            "LOGURU_DIAGNOSE": "NO",
            "JOBS_POLL_INTERVAL_SECONDS": "60",
            "JOBS_LEASE_RENEW_SECONDS": "1",
            "JOBS_LEASE_RENEW_JITTER_SECONDS": "0",
        },
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _exercise_standalone_worker(phase: str, signum: signal.Signals) -> None:
    renew_error = None
    if phase in {"lock-timeout", "statement-timeout"}:
        from psycopg.errors import LockNotAvailable, QueryCanceled

        renew_error = LockNotAvailable if phase == "lock-timeout" else QueryCanceled

    calls: list[str] = []
    claim_may_proceed = threading.Event()
    initial_renewal = threading.Event()
    renewal_after_signal = threading.Event()

    def send_shutdown(loop: asyncio.AbstractEventLoop) -> None:
        calls.append("signal")
        os.kill(os.getpid(), signum)
        # Let the loop handle the signal before the claim proceeds.
        loop.call_soon(claim_may_proceed.set)

    to_thread = asyncio.to_thread

    async def signal_before_executor_entry(fn, /, *args, **kwargs):
        loop = asyncio.get_running_loop()

        def run():
            if "signal" not in calls:
                loop.call_soon_threadsafe(send_shutdown, loop)
                assert claim_may_proceed.wait(5), "executor never released to enter the claim"
            return fn(*args, **kwargs)

        return await to_thread(run)

    class FakeJobs:
        _ACQUIRE_GATE_ENABLED = False

        @classmethod
        def set_acquire_gate(cls, enabled: bool) -> None:
            cls._ACQUIRE_GATE_ENABLED = enabled

        def __init__(self) -> None:
            self.loop = asyncio.get_running_loop()

        def acquire_next_job(self, **_kwargs):
            if self._ACQUIRE_GATE_ENABLED:
                return None
            if "claim" in calls:
                raise SystemExit("worker attempted a second claim after shutdown")
            calls.append("claim")
            if phase in {"idle", "acquire-error"}:
                self.loop.call_soon_threadsafe(self.loop.call_later, 0.1, send_shutdown, self.loop)
                if phase == "acquire-error":
                    raise RuntimeError("fake acquire failure")
                return None
            if phase == "claiming":
                self.loop.call_soon_threadsafe(send_shutdown, self.loop)
                assert claim_may_proceed.wait(5), "claim never released"
            return {"id": 1, "owner_user_id": "1", "lease_id": "lease-1", "job_type": "import"}

        def get_job(self, _job_id):
            return {"status": "processing"}

        def renew_job_lease(self, job_id, *, seconds, worker_id, lease_id):
            assert (job_id, worker_id, lease_id) == (1, "cb-core-worker", "lease-1")
            if renew_error is not None and "signal" in calls and "renew-failed" not in calls:
                calls.append("renew-failed")
                raise renew_error("simulated PostgreSQL timeout")
            calls.append("renew")
            initial_renewal.set()
            if "signal" in calls:
                renewal_after_signal.set()

        def complete_job(self, job_id, *, worker_id, lease_id, completion_token):
            assert (job_id, worker_id, lease_id, completion_token) == (1, "cb-core-worker", "lease-1", "lease-1")
            if phase == "terminalizing":
                send_shutdown(self.loop)
            calls.append("complete")

    class FakeChatbooks:
        def __init__(self, *_args, **_kwargs) -> None:
            self.loop = asyncio.get_running_loop()

        def _get_import_job(self, _job_id):
            return None

        def _import_chatbook_sync(self, *_args):
            if phase == "processing" or renew_error is not None:
                assert initial_renewal.wait(5), "lease never renewed before signal"
                self.loop.call_soon_threadsafe(send_shutdown, self.loop)
            if phase != "terminalizing":
                assert renewal_after_signal.wait(5), "lease stopped renewing on shutdown"
            return True, "", {}

        async def finalize_account_restore(self, *result):
            return result

    @contextlib.contextmanager
    def record_cleanup(**_kwargs):
        try:
            yield
        finally:
            calls.append("cleanup")

    # Substitute service imports before startup so the child cannot initialize databases.
    core = "tldw_Server_API.app.core"
    fake_modules = {
        f"{core}.Jobs.manager": SimpleNamespace(JobManager=FakeJobs),
        f"{core}.Chatbooks.chatbook_service": SimpleNamespace(
            ChatbookService=FakeChatbooks, record_failed_import_result=None,
        ),
        f"{core}.DB_Management.ChaChaNotes_DB": SimpleNamespace(CharactersRAGDB=lambda **_kwargs: None),
        f"{core}.DB_Management.db_path_utils": SimpleNamespace(
            DatabasePaths=SimpleNamespace(get_chacha_db_path=lambda _owner: "unused"),
        ),
        f"{core}.DB_Management.chacha.operation_scope": SimpleNamespace(chacha_operation=record_cleanup),
        f"{core}.Metrics": SimpleNamespace(get_metrics_registry=lambda: SimpleNamespace(increment=lambda *a, **kw: None)),
    }
    signals = (signal.SIGTERM, signal.SIGINT)
    original_handlers = [signal.getsignal(sig) for sig in signals]
    with contextlib.ExitStack() as patches:
        patches.enter_context(patch.dict(sys.modules, fake_modules))
        if phase == "before-claim":
            patches.enter_context(patch.object(asyncio, "to_thread", signal_before_executor_entry))
        runpy.run_module("tldw_Server_API.app.services.core_jobs_worker", run_name="__main__")
    assert [signal.getsignal(sig) for sig in signals] == original_handlers
    assert not FakeJobs._ACQUIRE_GATE_ENABLED, "standalone worker left acquisitions gated"
    if phase in {"idle", "acquire-error"}:
        assert calls == ["claim", "signal"], calls
    elif phase == "before-claim":
        assert calls == ["signal"], calls
    else:
        assert calls[0] == "claim" and calls[-2:] == ["complete", "cleanup"], calls
        if phase in {"claiming", "processing"}:
            assert "renew" in calls[calls.index("signal") + 1 : -2], calls
        if renew_error is not None:
            failed_renewal = calls.index("renew-failed")
            assert "signal" in calls[:failed_renewal] and "renew" in calls[failed_renewal + 1 : -2], calls


if __name__ == "__main__":
    from tldw_Server_API.tests.helpers.offline_network import block_live_network

    with block_live_network(fixture_endpoints=frozenset()) as attempts:
        _exercise_standalone_worker(sys.argv[1], signal.Signals[sys.argv[2]])
    assert not attempts, attempts.details
