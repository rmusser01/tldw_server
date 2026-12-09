from __future__ import annotations

import base64
import io

from PIL import Image as PILImage
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.endpoints.character_messages import router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import (
    ensure_default_character,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit

def _make_png_b64(color: tuple[int, int, int]) -> str:
    buf = io.BytesIO()
    PILImage.new("RGB", (2, 2), color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


_PNG_1_B64 = _make_png_b64((255, 0, 0))
_PNG_2_B64 = _make_png_b64((0, 0, 255))


@pytest.fixture()
def multi_image_api(tmp_path):
    db = CharactersRAGDB(db_path=tmp_path / "ChaChaNotes.db", client_id="test-client")
    char_id = ensure_default_character(db)
    conv_id = db.add_conversation(
        {
            "id": "conv-multi-img-1",
            "character_id": char_id,
            "title": "Multi-image test",
            "root_id": "conv-multi-img-1",
            "client_id": "1",
            "version": 1,
        }
    )
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    async def _fake_user() -> User:
        return User(id=1, username="tester", email="tester@example.com", is_active=True, roles=["user"])

    async def _fake_db() -> CharactersRAGDB:
        return db

    app.dependency_overrides[get_request_user] = _fake_user
    app.dependency_overrides[get_chacha_db_for_user] = _fake_db

    with TestClient(app) as client:
        yield client, db, conv_id


def test_post_message_persists_multiple_ordered_images_and_returns_them_on_reopen(
    multi_image_api,
) -> None:
    client, db, conv_id = multi_image_api

    resp = client.post(
        f"/api/v1/chats/{conv_id}/messages",
        json={
            "role": "user",
            "content": "Compare these two screenshots",
            "images_base64": [
                f"data:image/png;base64,{_PNG_1_B64}",
                f"data:image/png;base64,{_PNG_2_B64}",
            ],
        },
    )
    assert resp.status_code == 201, resp.text
    msg_id = resp.json()["id"]

    stored = db.get_message_images(msg_id)
    assert len(stored) == 2
    assert stored[0]["image_data"] == base64.b64decode(_PNG_1_B64)
    assert stored[1]["image_data"] == base64.b64decode(_PNG_2_B64)

    # Cold reopen via GET ?include_images=true returns both ordered images
    listed = client.get(f"/api/v1/chats/{conv_id}/messages?include_images=true")
    assert listed.status_code == 200, listed.text
    items = listed.json()["messages"]
    assert len(items) == 1
    assert len(items[0]["images"]) == 2
    assert _PNG_1_B64 in items[0]["images"][0]
    assert _PNG_2_B64 in items[0]["images"][1]


def test_post_message_allows_image_only_with_images_base64_and_rejects_over_limit(
    multi_image_api,
) -> None:
    client, db, conv_id = multi_image_api

    ok = client.post(
        f"/api/v1/chats/{conv_id}/messages",
        json={
            "role": "user",
            "images_base64": [f"data:image/png;base64,{_PNG_1_B64}"],
        },
    )
    assert ok.status_code == 201, ok.text
    ok_payload = ok.json()
    stored_msg = db.get_message_by_id(ok_payload["id"])
    assert stored_msg is not None
    assert stored_msg["image_data"] == base64.b64decode(_PNG_1_B64)
    listed = client.get(f"/api/v1/chats/{conv_id}/messages?include_images=true")
    assert listed.status_code == 200, listed.text
    assert _PNG_1_B64 in listed.json()["messages"][0]["images"][0]

    too_many = client.post(
        f"/api/v1/chats/{conv_id}/messages",
        json={
            "role": "user",
            "content": "Too many",
            "images_base64": [f"data:image/png;base64,{_PNG_1_B64}"] * 9,
        },
    )
    assert too_many.status_code == 422
    error_detail = too_many.json().get("detail")
    assert error_detail
    assert any("images_base64" in str(item) for item in (error_detail if isinstance(error_detail, list) else [error_detail]))
