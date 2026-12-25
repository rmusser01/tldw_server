from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints.audio import audiobooks as ab
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

pytestmark = pytest.mark.unit


class _LoggerStub:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.warning_messages: list[str] = []

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.debug_messages.append(message.format(*args) if args else message)

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warning_messages.append(message.format(*args) if args else message)


class _BrokenPayloadItem:
    def pop(self, *args: Any, **kwargs: Any) -> None:
        raise AttributeError("subtitle override leaked /private/audiobooks/request.json")


class _AudiobookJobManagerStub:
    def create_job(self, **kwargs: Any) -> dict[str, Any]:
        return {"id": 123, "status": "queued"}


class _AudiobookJobRequestStub:
    queue = None
    items = [SimpleNamespace(subtitles=None, model_fields_set=set())]

    def model_dump(self) -> dict[str, Any]:
        return {"project_title": "Example", "items": [_BrokenPayloadItem()]}


def _subtitle_request(**kwargs: Any) -> ab.SubtitleExportRequest:
    payload: dict[str, Any] = {
        "format": "srt",
        "mode": "sentence",
        "variant": "wide",
        "persist": True,
        "alignment": {
            "engine": "kokoro",
            "sample_rate": 24000,
            "words": [
                {"word": "Hello", "start_ms": 0, "end_ms": 400},
                {"word": "world.", "start_ms": 450, "end_ms": 900},
            ],
        },
    }
    payload.update(kwargs)
    return ab.SubtitleExportRequest(**payload)


def _user() -> User:
    return User(id=1, username="tester", email="tester@example.com", is_active=True, is_admin=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["update_audiobook_output_usage", "create_audiobook_artifact", "delete_output_artifact"])
async def test_export_subtitles_rolls_back_and_sanitizes_failure(monkeypatch, tmp_path, failure):
    logger = _LoggerStub()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    monkeypatch.setattr(ab, "logger", logger)
    db = ab.CollectionsDatabase(1)
    db.create_audiobook_project(project_id="abk_test", title="Book", source_ref=None, status="completed", settings_json=None)
    request = _subtitle_request(project_id="abk_test")
    if failure == "delete_output_artifact":
        response = await ab.export_subtitles(request=request, _current_user=_user(), collections_db=db)
        row = db.get_output_artifact(int(response.headers["X-Subtitle-Output-Id"]))
        (ab.DatabasePaths.get_user_outputs_dir(1) / row.storage_path).unlink()

    def fail(*_args, **_kwargs):
        raise RuntimeError("sensitive path /private/audiobooks/cache.db")

    monkeypatch.setattr(db, failure, fail)
    with pytest.raises(ab.HTTPException) as rejected:
        await ab.export_subtitles(request=request, _current_user=_user(), collections_db=db)
    assert rejected.value.status_code == 500
    assert rejected.value.detail == "subtitle_publication_failed"
    assert len(logger.warning_messages) == 1
    assert "/private/audiobooks" not in logger.warning_messages[0]
    if failure != "delete_output_artifact":
        assert db.list_output_artifacts_by_types(types=["audiobook_subtitle"])[1] == 0


@pytest.mark.asyncio
async def test_create_audiobook_job_sanitizes_subtitle_override_cleanup_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = _LoggerStub()
    monkeypatch.setattr(ab, "logger", logger)
    monkeypatch.setattr(ab, "_get_job_manager", lambda: _AudiobookJobManagerStub())

    response = await ab.create_audiobook_job(
        request=_AudiobookJobRequestStub(),
        _current_user=_user(),
    )

    assert response.job_id == 123
    assert response.status == "queued"
    assert logger.debug_messages == ["Failed to remove subtitle override"]
    assert "/private/audiobooks/request.json" not in logger.debug_messages[0]
