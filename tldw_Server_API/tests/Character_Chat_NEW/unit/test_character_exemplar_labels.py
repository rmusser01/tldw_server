"""Compatibility checks for the exemplar register label."""

import pytest

from tldw_Server_API.app.api.v1.schemas.character_schemas import (
    CharacterExemplarIn,
    CharacterExemplarLabels,
    CharacterExemplarUpdate,
)


@pytest.mark.unit
def test_register_round_trip_and_update() -> None:
    """Preserve register on the wire and in partial updates."""
    exemplar = CharacterExemplarIn(text="Hello", labels={"register": "formal"})
    assert exemplar.labels.register == "formal"
    assert exemplar.model_dump(by_alias=True)["labels"]["register"] == "formal"
    assert "register" in CharacterExemplarLabels.model_json_schema()["properties"]
    labels = exemplar.labels.model_copy(update={"register": None})
    update = CharacterExemplarUpdate(labels=labels)
    assert update.model_dump(exclude_unset=True) == {"labels": {"register": None}}
