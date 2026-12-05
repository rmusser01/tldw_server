from __future__ import annotations

import pytest

from tldw_Server_API.app.services import connectors_worker


@pytest.mark.unit
def test_ingest_connector_media_uses_media_repository_for_media_db_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _MediaDb:
        backend = object()

    class _FakeRepo:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def add_media_with_keywords(self, **kwargs):
            self.calls.append(kwargs)
            return 17, "repo-uuid", "ok"

    fake_repo = _FakeRepo()
    media_db = _MediaDb()

    monkeypatch.setattr(connectors_worker, "get_media_repository", lambda db: fake_repo, raising=False)

    result = connectors_worker._ingest_connector_media(
        media_db=media_db,
        url="drive://file-1",
        title="Connector Doc",
        media_type="document",
        content="body",
        keywords=["drive"],
        overwrite=False,
        safe_metadata='{"provider":"drive"}',
    )

    assert result == (17, "repo-uuid", "ok")
    assert fake_repo.calls == [
        {
            "url": "drive://file-1",
            "title": "Connector Doc",
            "media_type": "document",
            "content": "body",
            "keywords": ["drive"],
            "overwrite": False,
            "safe_metadata": '{"provider":"drive"}',
        }
    ]


@pytest.mark.unit
def test_create_connector_media_db_uses_shared_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def _fake_create_media_database(client_id, *, db_path=None, **kwargs):
        captured["client_id"] = client_id
        captured["db_path"] = db_path
        captured["kwargs"] = kwargs
        return "connector-db"

    import tldw_Server_API.app.core.DB_Management.db_path_utils as db_path_utils

    monkeypatch.setattr(
        connectors_worker,
        "create_media_database",
        _fake_create_media_database,
        raising=False,
    )
    monkeypatch.setattr(
        db_path_utils.DatabasePaths,
        "get_media_db_path",
        lambda user_id: f"/tmp/user-{user_id}.db",
    )

    result = connectors_worker._create_connector_media_db(42)

    assert result == "connector-db"
    assert captured["client_id"] == "42"
    assert captured["db_path"] == "/tmp/user-42.db"
    assert captured["kwargs"] == {}


@pytest.mark.unit
@pytest.mark.parametrize("location", ("response.status_code", "response.status", "status_code", "status"))
@pytest.mark.parametrize("status", (401, "401", 403))
def test_unauthorized_error_status_locations(location, status) -> None:
    from types import SimpleNamespace

    error = RuntimeError("synthetic provider failure")
    if location.startswith("response."):
        error.response = SimpleNamespace(**{location.split(".")[1]: status})
    else:
        setattr(error, location, status)

    assert connectors_worker._is_unauthorized(error) is (int(status) == 401)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("message", "status", "expected"),
    (
        ("UNAUTHORIZED", None, True),
        ("provider returned 401", None, True),
        ("unrelated failure", None, False),
        ("unauthorized", "invalid", True),
        ("unrelated failure", "invalid", False),
        ("unauthorized", 403, True),
    ),
)
def test_unauthorized_error_preserves_message_fallback(message, status, expected) -> None:
    error = RuntimeError(message)
    error.status_code = status

    assert connectors_worker._is_unauthorized(error) is expected


@pytest.mark.unit
def test_unauthorized_error_preserves_status_precedence() -> None:
    from types import SimpleNamespace

    error = RuntimeError("unrelated failure")
    error.response = SimpleNamespace(status_code=403, status=401)
    error.status_code = 401

    assert connectors_worker._is_unauthorized(error) is False


@pytest.mark.unit
def test_unauthorized_error_does_not_swallow_unexpected_property_failure() -> None:
    failure = RuntimeError("synthetic status property failure")

    class ProviderError(Exception):
        @property
        def response(self):
            raise failure

    with pytest.raises(RuntimeError) as raised:
        connectors_worker._is_unauthorized(ProviderError())

    assert raised.value is failure
