from tldw_Server_API.app.api.v1.API_Deps import personalization_deps


class _FailingPersonalizationDB:
    def insert_usage_event(self, event):
        raise RuntimeError("usage backend exploded /tmp/secret")


def test_usage_event_logger_fail_open_logs_safe_message():
    messages: list[str] = []
    sink_id = personalization_deps.logger.add(
        lambda message: messages.append(str(message.record.get("message") or "")),
        level="DEBUG",
        format="{message}",
    )
    try:
        result = personalization_deps.UsageEventLogger(
            user_id="user-1",
            db=_FailingPersonalizationDB(),
        ).log_event("media.view", resource_id="resource-1")
    finally:
        personalization_deps.logger.remove(sink_id)

    rendered_logs = "\n".join(messages)
    assert result is None
    assert "UsageEventLogger failed (non-fatal)" in rendered_logs
    assert "usage backend exploded" not in rendered_logs
    assert "/tmp/secret" not in rendered_logs


def test_get_companion_collections_db_for_user_sanitizes_errors(monkeypatch):
    import pytest
    from fastapi import HTTPException

    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    messages: list[str] = []
    sink_id = personalization_deps.logger.add(
        lambda message: messages.append(str(message.record.get("message") or "")),
        level="ERROR",
        format="{message}",
    )
    try:
        monkeypatch.setattr(
            personalization_deps.CollectionsDatabase,
            "for_user",
            staticmethod(lambda **_kwargs: (_ for _ in ()).throw(DatabaseError("postgresql://user:supersecret@db/app"))),
        )
        with pytest.raises(HTTPException) as db_exc:
            personalization_deps.get_companion_collections_db_for_user(User(id="user@example.com", username="tester"))
        assert db_exc.value.status_code in (500, 503)
        assert "supersecret" not in str(db_exc.value.detail)

        monkeypatch.setattr(
            personalization_deps.CollectionsDatabase,
            "for_user",
            staticmethod(lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("raw path /tmp/private_dsn"))),
        )
        with pytest.raises(HTTPException) as gen_exc:
            personalization_deps.get_companion_collections_db_for_user(User(id="user@example.com", username="tester"))
        assert gen_exc.value.status_code == 500
        assert gen_exc.value.detail == "Collections DB unavailable"
    finally:
        personalization_deps.logger.remove(sink_id)

    rendered_logs = "\n".join(messages)
    assert "error_type=DatabaseError" in rendered_logs
    assert "error_type=RuntimeError" in rendered_logs
    assert "supersecret" not in rendered_logs
    assert "/tmp/private_dsn" not in rendered_logs
