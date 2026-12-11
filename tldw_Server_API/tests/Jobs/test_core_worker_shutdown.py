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
import time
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
        ("claim-lock-timeout", signal.SIGTERM),
        ("claim-statement-timeout", signal.SIGTERM),
        ("claim-unknown-outcome", signal.SIGTERM),
        ("claim-unknown-timeout", signal.SIGTERM),
        ("before-claim", signal.SIGTERM),
        ("claiming", signal.SIGTERM),
        ("processing", signal.SIGTERM),
        ("processing", signal.SIGINT),
        ("lock-timeout", signal.SIGTERM),
        ("statement-timeout", signal.SIGTERM),
        ("lost-lease", signal.SIGTERM),
        ("lost-export", signal.SIGTERM),
        ("ack-rejected", signal.SIGTERM),
        ("terminalizing", signal.SIGTERM),
    ],
)
def test_standalone_worker_drains_on_signal(tmp_path: Path, phase: str, signum: signal.Signals) -> None:
    renewal_timeout = phase in {"lock-timeout", "statement-timeout"}
    if renewal_timeout or phase.startswith("claim-"):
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
            "JOBS_LEASE_SECONDS": "3" if renewal_timeout else "60",
            "JOBS_LEASE_RENEW_SECONDS": "2" if renewal_timeout else "1",
            "JOBS_LEASE_RENEW_JITTER_SECONDS": "0",
        },
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    if phase == "claim-unknown-outcome":
        assert result.returncode != 0 and result.stderr.rstrip().endswith("QueryCanceled: unknown claim outcome")
    elif phase == "claim-unknown-timeout":
        assert result.returncode != 0 and result.stderr.rstrip().endswith("TimeoutError: unknown claim outcome")
    else:
        assert result.returncode == 0, result.stderr


def _exercise_standalone_worker(phase: str, signum: signal.Signals) -> None:
    renew_error = None
    if phase in {"lock-timeout", "statement-timeout"}:
        from psycopg.errors import LockNotAvailable, QueryCanceled

        renew_error = LockNotAvailable if phase == "lock-timeout" else QueryCanceled

    archive = Path.cwd() / "shared-test-archive.zip"
    if phase in {"lost-lease", "ack-rejected"}:
        archive.write_bytes(b"unacknowledged import")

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
            if phase == "claiming" or phase.startswith("claim-"):
                self.loop.call_soon_threadsafe(send_shutdown, self.loop)
                assert claim_may_proceed.wait(5), "claim never released"
            if phase.startswith("claim-"):
                from psycopg.errors import LockNotAvailable, QueryCanceled

                if phase == "claim-unknown-outcome":
                    raise QueryCanceled("unknown claim outcome")
                if phase == "claim-unknown-timeout":
                    raise TimeoutError("unknown claim outcome")
                cause = LockNotAvailable if phase == "claim-lock-timeout" else QueryCanceled
                if _kwargs.get("cooperative"):
                    from tldw_Server_API.app.core.Utils.jobs_errors import JobClaimRolledBack

                    calls.append("rollback")
                    raise JobClaimRolledBack("claim timed out and rolled back") from cause()
                raise cause("claim timeout was not classified")
            seconds = _kwargs["lease_seconds"]
            self.expiry = time.monotonic() + seconds
            claim = {
                "id": 1,
                "uuid": "uuid-1",
                "owner_user_id": "1",
                "lease_id": "lease-1",
                "job_type": "export" if phase == "lost-export" else "import",
                "lease_deadline_monotonic": self.expiry,
            }
            if phase in {"lost-lease", "ack-rejected"}:
                claim["payload"] = {"file_token": archive.name}
            return claim

        def get_job(self, _job_id):
            return {"status": "processing"}

        def renew_owned_job_lease(self, job_id, *, seconds, worker_id, lease_id):
            assert (job_id, worker_id, lease_id) == (1, "cb-core-worker", "lease-1")
            now = time.monotonic()
            if now >= self.expiry:
                calls.append("renew-after-expiry")
                renewal_after_signal.set()
                return None
            if phase in {"lost-lease", "lost-export"} and "signal" in calls:
                calls.append("lease-lost")
                renewal_after_signal.set()
                return None
            if renew_error is not None and "signal" in calls and "renew-failed" not in calls:
                calls.append("renew-failed")
                raise renew_error("simulated PostgreSQL timeout")
            calls.append("renew")
            self.expiry = now + seconds
            initial_renewal.set()
            if "signal" in calls:
                renewal_after_signal.set()
            return self.expiry

        def complete_job(self, job_id, *, result=None, worker_id, lease_id, completion_token, expected_uuid=None, enforce=False):
            assert (job_id, worker_id, lease_id, completion_token) == (1, "cb-core-worker", "lease-1", "lease-1")
            if phase == "terminalizing":
                send_shutdown(self.loop)
            if phase == "ack-rejected":
                assert enforce, "cooperative acknowledgments must verify this lease"
                calls.append("ack-rejected")
                return False
            calls.append("complete")
            return True

    class FakeChatbooks:
        export_dir = Path.cwd()

        def __init__(self, *_args, **_kwargs) -> None:
            self.loop = asyncio.get_running_loop()

        def _get_import_job(self, _job_id):
            return None

        def _get_export_job(self, _job_id):
            return None

        async def _create_chatbook_sync_wrapper(self, **_kwargs):
            ok, msg, _ = await to_thread(self._import_chatbook_sync)
            output = self.export_dir / "unpublished.zip"
            output.write_bytes(b"test export")
            return ok, msg, str(output)

        def _import_chatbook_sync(self, *_args):
            if phase in {"processing", "lost-lease", "lost-export", "ack-rejected"} or renew_error is not None:
                assert initial_renewal.wait(5), "lease never renewed before signal"
                self.loop.call_soon_threadsafe(send_shutdown, self.loop)
            if phase != "terminalizing":
                assert renewal_after_signal.wait(5), "lease stopped renewing on shutdown"
            return True, "", {}

        async def finalize_account_restore(self, *result):
            if phase == "lost-lease":
                calls.append("linked-finalize")
            return result

        def _resolve_import_archive_path(self, _file_ref):
            calls.append("archive-cleanup")
            return archive

    @contextlib.contextmanager
    def record_cleanup(**_kwargs):
        try:
            yield
        finally:
            calls.append("cleanup")

    class _FakeCancelledChatbook(RuntimeError):
        pass

    class _FakeLostChatbookLease(RuntimeError):
        pass

    async def _fake_handle_export(svc, _payload, _job_id):
        _ok, _msg, path = await svc._create_chatbook_sync_wrapper()
        return {"path": path}

    async def _fake_handle_import(svc, _payload, _job_id):
        await to_thread(svc._import_chatbook_sync)
        return {}

    async def _fake_execute(_jm, svc, job, action, handler):
        outcome = await handler(svc, job.get("payload") or {}, None)
        if phase == "lost-export":
            Path(outcome["path"]).unlink(missing_ok=True)
            raise _FakeLostChatbookLease("lease lost")
        return outcome

    # Substitute service imports before startup so the child cannot initialize databases.
    core = "tldw_Server_API.app.core"
    fake_modules = {
        f"{core}.Jobs.manager": SimpleNamespace(JobManager=FakeJobs),
        f"{core}.Chatbooks.chatbook_service": SimpleNamespace(
            ChatbookService=FakeChatbooks, record_failed_import_result=None,
        ),
        f"{core}.Chatbooks.leased_execution": SimpleNamespace(
            CancelledChatbook=_FakeCancelledChatbook,
            LostChatbookLease=_FakeLostChatbookLease,
            execute=_fake_execute,
        ),
        f"{core}.Chatbooks.services.jobs_worker": SimpleNamespace(
            _handle_export=_fake_handle_export,
            _handle_import=_fake_handle_import,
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
    if phase in {"lost-lease", "ack-rejected"}:
        assert archive.read_bytes() == b"unacknowledged import"
    assert not FakeJobs._ACQUIRE_GATE_ENABLED, "standalone worker left acquisitions gated"
    if phase.startswith("claim-unknown-"):
        return
    if phase in {"idle", "acquire-error"}:
        assert calls == ["claim", "signal"], calls
    elif phase.startswith("claim-"):
        assert calls == ["claim", "signal", "rollback"], calls
    elif phase == "before-claim":
        assert calls == ["signal"], calls
    elif phase in {"lost-lease", "lost-export"}:
        assert calls == ["claim", "renew", "signal", "lease-lost", "cleanup"], calls
        assert not (Path.cwd() / "unpublished.zip").exists()
    elif phase == "ack-rejected":
        assert calls[-2:] == ["ack-rejected", "cleanup"] and "archive-cleanup" not in calls, calls
    else:
        assert calls[0] == "claim" and calls[-2:] == ["complete", "cleanup"], calls
        assert "renew-after-expiry" not in calls, calls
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
