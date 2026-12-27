import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


pytestmark = pytest.mark.unit


@pytest.fixture
def playlist_preflight_client(monkeypatch):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "test-api-key-12345")

    from tldw_Server_API.app.api.v1.endpoints.media import playlist_preflight

    app = FastAPI()
    app.include_router(playlist_preflight.router, prefix="/api/v1/media", tags=["media"])
    with TestClient(app) as client:
        yield client, playlist_preflight


def test_playlist_preflight_endpoint_returns_metadata_only_items(
    playlist_preflight_client,
    monkeypatch,
):
    client, playlist_preflight = playlist_preflight_client

    from tldw_Server_API.app.api.v1.schemas.media_playlist_preflight import (
        PlaylistPreflightItem,
        PlaylistPreflightResponse,
    )

    def fake_preflight_playlist_url(url: str, *, max_items: int):
        assert url == "https://www.youtube.com/playlist?list=PLtest"
        assert max_items == 34
        return PlaylistPreflightResponse(
            source_url=url,
            source_kind="youtube_playlist",
            playlist_id="PLtest",
            playlist_title="Conference 2010",
            video_id=None,
            item_count=1,
            selected_count=1,
            duplicate_count=0,
            warnings=[],
            items=[
                PlaylistPreflightItem(
                    ordinal=1,
                    source_url="https://www.youtube.com/watch?v=abc123",
                    normalized_source_id="youtube:video:abc123",
                    source_kind="youtube_video",
                    title="Opening Keynote",
                    speaker="Conference Org",
                    duration_seconds=120,
                    published_at=None,
                    thumbnail_url=None,
                    duplicate_status="new",
                    duplicate_of_ordinal=None,
                    selected=True,
                )
            ],
        )

    monkeypatch.setattr(
        playlist_preflight,
        "preflight_playlist_url",
        fake_preflight_playlist_url,
        raising=True,
    )

    resp = client.post(
        "/api/v1/media/playlists/preflight",
        json={
            "url": "https://www.youtube.com/playlist?list=PLtest",
            "max_items": 34,
        },
        headers={"X-API-KEY": "test-api-key-12345"},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["playlist_title"] == "Conference 2010"
    assert body["items"][0]["source_url"] == "https://www.youtube.com/watch?v=abc123"
    assert body["items"][0]["duplicate_status"] == "new"
    assert "cookies" not in resp.text.lower()
    assert "authorization" not in resp.text.lower()


def test_playlist_preflight_endpoint_returns_timeout_status(
    playlist_preflight_client,
    monkeypatch,
):
    client, playlist_preflight = playlist_preflight_client

    async def timeout_preflight(payload):
        assert payload.url == "https://www.youtube.com/playlist?list=PLtest"
        assert payload.max_items == 34
        assert payload.timeout_seconds == 1
        raise asyncio.TimeoutError

    monkeypatch.setattr(
        playlist_preflight,
        "_run_preflight_with_timeout",
        timeout_preflight,
        raising=True,
    )

    resp = client.post(
        "/api/v1/media/playlists/preflight",
        json={
            "url": "https://www.youtube.com/playlist?list=PLtest",
            "max_items": 34,
            "timeout_seconds": 1,
        },
        headers={"X-API-KEY": "test-api-key-12345"},
    )

    assert resp.status_code == 504
    assert resp.json()["detail"] == "playlist_preflight_timeout"


def test_playlist_preflight_endpoint_maps_invalid_extractor_result_to_bad_gateway(
    playlist_preflight_client,
    monkeypatch,
):
    client, playlist_preflight = playlist_preflight_client

    async def invalid_preflight_result(payload):
        return {
            "source_url": payload.url,
            "source_kind": "youtube_playlist",
        }

    monkeypatch.setattr(
        playlist_preflight,
        "_run_preflight_with_timeout",
        invalid_preflight_result,
        raising=True,
    )

    resp = client.post(
        "/api/v1/media/playlists/preflight",
        json={
            "url": "https://www.youtube.com/playlist?list=PLtest",
            "max_items": 34,
        },
        headers={"X-API-KEY": "test-api-key-12345"},
    )

    assert resp.status_code == 502
    assert resp.json()["detail"] == "playlist_preflight_invalid_result"


def test_preflight_timeout_keeps_capacity_until_bounded_extraction_finishes(
    playlist_preflight_client,
    monkeypatch,
):
    """Timed-out HTTP requests keep their worker slots until extraction finishes."""
    from threading import Barrier, Event

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import playlist_preflight as core

    client, endpoint = playlist_preflight_client
    release = Event()
    calls = []

    class BlockingYoutubeDL:
        def __init__(self, options):
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, *, download):
            assert download is False
            if not release.wait(timeout=15):
                raise AssertionError("Test did not release the extractor")
            return {"entries": [{"id": "one"}, {"id": "two"}]}

    def request():
        return client.post(
            "/api/v1/media/playlists/preflight",
            json={"url": "https://www.youtube.com/playlist?list=PLtest", "max_items": 1, "timeout_seconds": 1},
            headers={"X-API-KEY": "test-api-key-12345"},
        )

    monkeypatch.setattr(core, "_youtube_dl_class", lambda: BlockingYoutubeDL)
    capacity = endpoint._PLAYLIST_PREFLIGHT_MAX_WORKERS
    try:
        for _ in range(capacity):
            timed_out = request()
            assert timed_out.status_code == 504
            assert timed_out.json()["detail"] == "playlist_preflight_timeout"
        busy = request()
        assert busy.status_code == 429
        assert busy.json()["detail"] == "playlist_preflight_busy"
        assert len(calls) == capacity
    finally:
        release.set()

    # Each barrier participant occupies a distinct worker, so all prior calls
    # have released their slots before the next request, without sleeping.
    barrier = Barrier(capacity, timeout=5)
    workers = [endpoint._PLAYLIST_PREFLIGHT_EXECUTOR.submit(barrier.wait) for _ in range(capacity)]
    for worker in workers:
        worker.result(timeout=6)
    recovered = request()
    assert recovered.status_code == 200, recovered.text
    assert [options["playlist_items"] for options in calls] == ["1:2"] * (capacity + 1)
    assert recovered.json()["item_count"] == 1
    assert recovered.json()["warnings"] == ["Playlist truncated to 1 items."]
