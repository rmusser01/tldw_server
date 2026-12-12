"""Verify worker and email ages in timezones on both sides of UTC."""

import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Claims_Extraction import claims_service

pytestmark = pytest.mark.unit
_START = datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()


@pytest.fixture(params=["UTC+8", "UTC-8"])
def local_zone(request, monkeypatch):
    """Restore both the environment and the C runtime's timezone after each case."""
    if not hasattr(time, "tzset"):
        pytest.skip("Changing the process timezone requires tzset")
    try:
        with monkeypatch.context() as patch:
            patch.setenv("TZ", request.param)
            time.tzset()
            yield
    finally:
        time.tzset()


def test_local_zone_cannot_shift_heartbeat_age(local_zone, monkeypatch):
    monkeypatch.setattr(claims_service, "time", SimpleNamespace(time=lambda: _START + 30))
    monkeypatch.setitem(claims_service.settings, "CLAIMS_REBUILD_HEARTBEAT_WARN_SEC", 600)
    live = claims_service._build_rebuild_health_summary_from_service({"last_heartbeat_ts": _START})
    stored = claims_service._build_rebuild_health_summary_from_persisted(
        {"last_worker_heartbeat": "2025-01-01T00:00:00Z", "last_processed_at": "2025-01-01 00:00:00"}
    )
    assert stored["last_processed_ts"] == _START
    for summary in (live, stored):
        assert summary["heartbeat_age_sec"] == 30
        assert summary["stale"] is False
    invalid = claims_service._build_rebuild_health_summary_from_persisted({"last_worker_heartbeat": "invalid"})
    assert invalid["heartbeat_age_sec"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("last", ["2025-01-01T00:00:00Z", "2025-01-01T05:30:00+05:30", "2025-01-01 00:00:00", "invalid"])
@pytest.mark.parametrize("age", [59, 60, 61])
async def test_digest_interval_uses_elapsed_utc_seconds(local_zone, monkeypatch, last, age):
    monkeypatch.setattr(claims_service, "time", SimpleNamespace(time=lambda: _START + age))
    monkeypatch.setitem(claims_service.settings, "CLAIMS_ALERT_EMAIL_DIGEST_ENABLED", True)
    db = SimpleNamespace(
        get_latest_claims_monitoring_event_delivery=lambda **kwargs: last,
        list_undelivered_claims_monitoring_events=lambda **kwargs: [],
    )
    result = await claims_service.send_claims_alert_email_digest_for_scheduler(target_user_id="1", db=db, interval_sec=60)
    assert result["skipped"] == ("interval" if age < 60 and last != "invalid" else "no_events")
