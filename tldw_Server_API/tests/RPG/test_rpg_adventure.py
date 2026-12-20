"""Owner preview, publication and disclosure of reviewed document excerpts."""

import pytest

from tldw_Server_API.app.core.RPG.adventure import Review, preview, publish
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGNotFoundError, RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.reducer import reduce_events

pytestmark = pytest.mark.unit


class Media:
    text = "# Scene: Canal\nFog\n## Maps\nCanal chart\nNPC: Jem\nEncounter: Guard\nTreasure: Key\nObjective: Dock"

    def get_media_by_id(self, mid, **kw):
        assert kw == {"include_deleted": False, "include_trash": False}
        return {"owner_user_id": 4, "title": "Secret", "content": self.text} if mid == 5 else None


def review(data):
    return Review(
        media_id=5,
        revision=data["revision"],
        expected_last_event_sequence=0,
        sections=[{"index": i, "visibility": "private" if i else "table"} for i in range(6)],
    )


def test_preview_is_owner_scoped_and_publish_pins_the_text():
    db = Media()
    for owner, mid in [(3, 5), (4, 9)]:
        with pytest.raises(RPGNotFoundError):
            preview(db, owner, mid)
    data = preview(db, 4, 5)
    assert [s["kind"] for s in data["sections"]] == ["scene", "map", "npc", "encounter", "treasure", "objective"]
    assert data["sections"][1]["line"] == 3
    assert "Fog" in data["sections"][0]["text"]
    event = publish(db, 4, review(data))
    state = reduce_events(RPGSnapshotState(), [dict(event, source_type="user")])
    assert len(state.adventure) == 6
    assert state.for_continuation().adventure == state.adventure
    with pytest.raises(RPGValidationError):
        reduce_events(state, [dict(event, source_type="model")])
    db.text = "A changed story"
    with pytest.raises(RPGConflictError):
        publish(db, 4, review(data))


def test_review_requires_distinct_explicit_choices_and_rejects_unknown_sections():
    from pydantic import ValidationError

    data = preview(Media(), 4, 5)
    body = review(data).model_dump()
    for rows in [[], [{"index": 0}], [{"index": 0, "visibility": "public"}]]:
        with pytest.raises(ValidationError):
            Review(**{**body, "sections": rows})
    for rows in [[body["sections"][0]] * 2, [{"index": 77, "visibility": "private"}]]:
        with pytest.raises(RPGValidationError):
            publish(Media(), 4, Review(**{**body, "sections": rows}))
