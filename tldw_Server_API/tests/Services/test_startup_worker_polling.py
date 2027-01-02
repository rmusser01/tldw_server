"""Check real worker entry points while one database poll remains in flight."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("domain", ["study_packs", "study_suggestions", "sharing", "audio", "audio_studio"])
async def test_poll_yields_and_returns_late_lease(monkeypatch: pytest.MonkeyPatch, domain: str) -> None:
    """Cancellation must leave time for the exact acquired lease to be returned."""
    from tldw_Server_API.app.core.Audio_Studio import jobs_worker as studio
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Sharing import shared_workspace_clone_jobs_worker as sharing
    from tldw_Server_API.app.core.TTS import tts_jobs_worker as tts
    from tldw_Server_API.app.services import study_pack_jobs_worker as packs
    from tldw_Server_API.app.services import study_suggestions_jobs_worker as suggestions

    module, factory, run = {
        "study_packs": (packs, "JobManager", packs.run_study_pack_jobs_worker),
        "study_suggestions": (suggestions, "JobManager", suggestions.run_study_suggestions_jobs_worker),
        "sharing": (sharing, "jobs_manager_from_env", sharing.run_shared_workspace_clone_jobs_worker),
        "audio": (tts, "_jobs_manager", tts.run_tts_jobs_worker),
        "audio_studio": (studio, "jobs_manager_from_env", studio.run_audio_studio_jobs_worker),
    }[domain]
    jobs = MagicMock(spec=JobManager)
    jobs.scoped_rls_context = JobManager.scoped_rls_context
    monkeypatch.setattr(module, factory, lambda: jobs)
    if module is sharing:
        runtime = MagicMock(audit_service=None)
        monkeypatch.setattr(sharing, "_build_default_runtime", AsyncMock(return_value=runtime))
        monkeypatch.setattr(sharing, "reconcile_shared_workspace_clone_jobs", AsyncMock())

    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    entered = asyncio.Event()
    resume = threading.Event()
    observed = []

    def poll(**kwargs):
        if module is tts and kwargs["queue"] != "default":
            # Exercise cancellation during the second claim when the main queue is empty.
            return None
        observed.append((threading.get_ident(), JobManager._RLS_DOMAIN_ALLOWLIST.get()))
        loop.call_soon_threadsafe(entered.set)
        if threading.get_ident() == owner:
            return None
        if not resume.wait(5):
            raise AssertionError("Loop did not resume the pending poll")
        return {"id": 42, "lease_id": "pending"}

    jobs.acquire_next_job.side_effect = poll
    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        [(worker, scope)] = observed
        assert worker != owner  # nosec B101 -- The application loop remains available.
        claim = jobs.acquire_next_job.call_args.kwargs
        assert claim["domain"] == domain  # nosec B101 -- Keep the original routing.
        if module is tts:
            assert claim["job_type"] == tts.TTS_JOB_TYPE  # nosec B101 -- Legacy claims stay typed.
        if module is studio:
            assert scope == domain  # nosec B101 -- The SDK copies the scoped context.
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()  # nosec B101 -- The worker still owns its pending claim.
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        jobs.release_job.assert_called_once_with(
            42, worker_id=claim["worker_id"], lease_id="pending", reason="worker_shutdown", enforce=True
        )
    finally:
        resume.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
