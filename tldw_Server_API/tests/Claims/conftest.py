import os
import sys

import pytest

_DISABLE_ROUTES = ("media", "audio", "audio-websocket")


def _merge_routes_disable(existing: str | None) -> str:
    parts = []
    seen = set()
    for raw in ((existing or "").split(",") + list(_DISABLE_ROUTES)):
        token = (raw or "").strip().lower()
        if not token or token in seen:
            continue
        seen.add(token)
        parts.append(token)
    return ",".join(parts)


@pytest.fixture(autouse=True)
def _claims_suite_minimal_app_env(monkeypatch):
    """Minimal app with the media and audio routes off, for each Claims test only.

    Session scope kept these settings for every later test on the same worker (TASK-13840).
    """
    monkeypatch.setenv("MINIMAL_TEST_APP", "1")
    monkeypatch.setenv("ROUTES_DISABLE", _merge_routes_disable(os.environ.get("ROUTES_DISABLE")))


@pytest.fixture(autouse=True)
def _stop_shared_claims_rebuild_worker(monkeypatch):
    """Stop the shared rebuild worker with the test that started it.

    Left running, it saves its health row every five seconds into whichever user
    database directory the current test has set (TASK-17830). Requesting
    ``monkeypatch`` keeps this test's directory in place for the final save.
    """
    yield
    module = sys.modules.get("tldw_Server_API.app.core.Claims_Extraction.claims_rebuild_service")
    service = getattr(module, "_service_singleton", None)
    if service is not None:
        workers = tuple(service._threads)
        service.stop()
        module._service_singleton = None
        # stop() gives up after a second; a slow save must not reach the next test.
        for worker in workers:
            worker.join(timeout=10)
            assert not worker.is_alive(), f"{worker.name} is still running after this test"
