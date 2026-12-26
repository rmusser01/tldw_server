"""Check the review queue idempotency boundary."""

import pytest

from tldw_Server_API.app.core.DB_Management.Moderation_Review_DB import ModerationReviewStore


@pytest.mark.parametrize("owner", ["7", None])
def test_replay_only_returns_same_subject(tmp_path, owner):
    store = ModerationReviewStore(tmp_path / "review.db")
    item = {"phase": "input", "source_type": "chat", "idempotency_key": "duplicate", "user_id": owner}
    original = store.upsert_item(item)
    with pytest.raises(ValueError, match="conflict"):
        store.upsert_item({**item, "user_id": "8"})
    assert store.upsert_item(item)["id"] == original["id"]
