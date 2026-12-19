"""Read legacy chat scopes without relaxing incoming settings validation."""

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture
def chat_id(test_client, character_db):
    """Store a chat belonging to the mounted client's user."""
    return character_db.add_conversation({"title": "Legacy scopes", "client_id": "1"})


@pytest.mark.parametrize("invalid", ["retired", 42, False, ["chat"], {"scope": "chat"}])
def test_legacy_scopes_use_read_defaults_only(test_client, auth_headers, character_db, chat_id, invalid):
    url = f"/api/v1/chats/{chat_id}/settings"
    defaults = {"greetingScope": "chat", "presetScope": "character", "memoryScope": "shared"}
    saved = dict.fromkeys(defaults, invalid)
    saved["authorNote"] = "Keep this note"
    character_db.upsert_conversation_settings(chat_id, saved)
    before = character_db.get_conversation_settings(chat_id)

    response = test_client.get(url, headers=auth_headers)
    assert response.status_code == 200, response.text
    assert response.json()["settings"] == {**defaults, "authorNote": "Keep this note"}
    for key in defaults:
        rejected = test_client.put(url, headers=auth_headers, json={"settings": {key: invalid}})
        assert rejected.status_code == 422, rejected.text
        assert f"Invalid {key}" in rejected.json()["detail"]
    assert character_db.get_conversation_settings(chat_id) == before


def test_scope_reads_preserve_absence_and_require_the_expected_user(test_client, auth_headers, character_db, chat_id):
    url = f"/api/v1/chats/{chat_id}/settings"
    empty = test_client.get(url, headers=auth_headers)
    assert empty.status_code == 200
    assert empty.json()["settings"] == {}
    assert character_db.get_conversation_settings(chat_id) is None

    settings = {"greetingScope": " ChArAcTer ", "presetScope": " CHAT", "memoryScope": "Both "}
    saved = test_client.put(url, headers=auth_headers, json={"settings": settings})
    assert saved.status_code == 200, saved.text
    response = test_client.get(url, headers=auth_headers)
    assert response.status_code == 200, response.text
    canonical = {key: value.strip().lower() for key, value in settings.items()}
    assert response.json()["settings"] == {**saved.json()["settings"], **canonical}

    stale = test_client.get(url, headers={**auth_headers, "X-TLDW-Expected-User-ID": "2"})
    assert stale.status_code == 412
    assert stale.json()["detail"]["code"] == "request_config_scope_changed"
    foreign = character_db.add_conversation({"title": "Foreign", "client_id": "2"})
    assert test_client.get(f"/api/v1/chats/{foreign}/settings", headers=auth_headers).status_code == 403
