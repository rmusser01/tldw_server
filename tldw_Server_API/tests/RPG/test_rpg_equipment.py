"""Equipment ownership, conservation and replay regressions."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.reducer import reduce_events

pytestmark = pytest.mark.unit


def item(action, key="i", owner="a", source="user", **data):
    return {
        "event_type": f"inventory.{action}",
        "source_type": source,
        "event_payload": {"item_id": key, "actor_id": owner, **data},
    }


def party():
    sheet = {
        "system": "fate",
        "level": 1,
        "abilities": [],
        "attributes": {"Sail": 3},
        "resources": {"fate_points": {"current": 1, "maximum": 3}},
    }
    return RPGSnapshotState(actors={key: {"actor_id": key, "sheet": sheet} for key in "ab"})


def acquire(**data):
    return item("acquired", **{"name": "Staff", "quantity": 1, **data})


equip = item("equipped", slot="hand")


@given(st.integers(2, 9999), st.integers(1, 9998))
def test_split_then_transfer_preserves_count(count, part):
    part = min(count - 1, part)
    state = reduce_events(party(), [acquire(quantity=count)])
    move = item("transferred", to_actor_id="b", quantity=part, new_item_id="j")
    split = reduce_events(state, [move])
    assert split.inventory["j"]["actor_id"] == "b"
    assert split.inventory["i"]["quantity"] == count - part
    with pytest.raises(RPGValidationError):
        reduce_events(split, [move])
    result = reduce_events(split, [item("transferred", "j", "b", to_actor_id="a", quantity=part)])
    assert sum(v["quantity"] for v in result.inventory.values() if v["actor_id"] == "a") == count
    assert state.inventory["i"]["quantity"] == count


def test_consume_clamps_and_does_not_resurrect():
    start = party()
    events = [acquire(resource="fate_points", restore=9), item("consumed")]
    result = reduce_events(start, events)
    assert result.actors["a"]["sheet"]["resources"]["fate_points"]["current"] == 3
    assert result.actors["b"]["sheet"]["resources"]["fate_points"]["current"] == 1
    assert result.inventory["i"]["quantity"] == 0
    assert result.for_continuation().inventory == reduce_events(party(), events).inventory
    for event in [events[1], events[0], item("item.upserted", quantity=1)]:
        with pytest.raises(RPGValidationError):
            reduce_events(result, [event])


def test_starter_gear_uses_same_slots_and_releases_them():
    kit = item("item.upserted", name="Rope", quantity=1)
    state = reduce_events(party(), [kit, equip, acquire(key="j")])
    second = item("equipped", "j", slot="hand")
    with pytest.raises(RPGValidationError):
        reduce_events(state, [second])
    result = reduce_events(state, [item("unequipped"), second])
    assert "slot" not in result.inventory["i"] and result.inventory["j"]["slot"] == "hand"


@pytest.mark.parametrize(
    "events",
    [[acquire(quantity=q)] for q in (-1, 0, False, 1.5, 10000)]
    + [
        [acquire(source="model")],
        [acquire(owner="x")],
        [acquire(), acquire()],
        [acquire(attribute="Swim", bonus=1)],
        [acquire(attribute="Sail")],
        [acquire(attribute="Sail", bonus=2, resource="fate_points", restore=1)],
        [acquire(resource="hp", restore=1)],
        [acquire(resource="fate_points", restore=1), equip],
        [acquire(), item("equipped", slot="body")],
        [acquire(quantity=2), equip],
        [acquire(), item("equipped", owner="b", slot="hand")],
        [acquire(), item("transferred", to_actor_id="x", quantity=1)],
        [acquire(), item("transferred", to_actor_id="a", quantity=1)],
        [acquire(), item("transferred", to_actor_id="b", quantity=2)],
        [acquire(quantity=2), item("transferred", to_actor_id="b", quantity=1)],
        [acquire(), equip, item("transferred", to_actor_id="b", quantity=1)],
        [acquire(), item("consumed")],
        [acquire(), item("item.upserted", quantity=42)],
        [item("item.upserted", slot="hand", bonus=20, attribute="Sail")],
        [item("item.upserted", quantity=-1)],
    ],
)
def test_rejects_invalid_gear(events):
    with pytest.raises(RPGValidationError):
        reduce_events(party(), events)


def test_historical_metadata_edits_remain_replayable_but_not_executable():
    """Earlier releases allowed descriptive rows with arbitrary keys and quantity edits."""
    legacy = [
        item("item.upserted", name="Rope", quantity=2, slot="hand", bonus=7, attribute="Sail"),
        item("item.upserted", quantity=1),
    ]
    old = reduce_events(party(), legacy, replay=True)
    assert old.inventory["i"]["quantity"] == 1
    other = reduce_events(old, [acquire(key="j"), item("equipped", "j", slot="hand")])
    assert other.inventory["j"]["slot"] == "hand"
    equipped = reduce_events(old, [equip])
    assert "bonus" not in equipped.inventory["i"]


def test_full_pool_rejects_second_consumption_and_legacy_transfer_bypass():
    """Do not charge a second item for a full pool or permit a legacy reassignment."""
    state = reduce_events(party(), [acquire(quantity=2, resource="fate_points", restore=3), item("consumed")])
    with pytest.raises(RPGValidationError):
        reduce_events(state, [item("consumed")])
    with pytest.raises(RPGValidationError):
        reduce_events(state, [item("item.upserted", owner="b")])
    assert state.inventory["i"]["quantity"] == 1


@pytest.mark.parametrize("actor", ["missing", None, ["a"]])
def test_legacy_ownership_requires_a_known_actor(actor):
    """A descriptive item may omit ownership, but it cannot point to a missing character."""
    with pytest.raises(RPGValidationError):
        reduce_events(party(), [item("item.upserted", owner=actor, name="Kit", quantity=1)])


def test_metadata_cannot_grant_effects_or_claim_equipment_slots():
    """A historical note could contain any property name, including new ones."""
    from tldw_Server_API.app.core.RPG.equipment import equipped_bonus

    legacy = item(
        "item.upserted",
        name="Kit",
        gear_system="fate",
        slot="hand",
        quantity=1,
        attribute="Sail",
        bonus=9,
        resource="fate_points",
        restore=99,
    )
    old = reduce_events(party(), [legacy], replay=True)
    assert equipped_bonus(old, "a", "Sail") == 0
    with pytest.raises(RPGValidationError):
        reduce_events(old, [item("consumed")])
    normal = reduce_events(old, [acquire(key="j", attribute="Sail", bonus=1), item("equipped", "j", slot="hand")])
    assert equipped_bonus(normal.for_continuation(), "a", "Sail") == 1
    promoted = reduce_events(old, [equip])
    assert promoted.managed_items == {"i": "fate"}
    assert equipped_bonus(promoted, "a", "Sail") == 0


def test_old_padded_identifier_cannot_redirect_item_or_recipient():
    """Never normalize an existing ID into another stack or actor."""
    kit = [item("item.upserted", key, name=key, quantity=1) for key in ("i", " i ")]
    old = reduce_events(party(), kit, replay=True)
    result = reduce_events(old, [item("equipped", " i ", slot="hand")])
    assert result.inventory[" i "]["slot"] == "hand"
    assert "slot" not in result.inventory["i"]
    with pytest.raises(RPGValidationError):
        reduce_events(old, [item("transferred", "i", quantity=1, to_actor_id=" b ")])
    with pytest.raises(RPGValidationError):
        reduce_events(old, [acquire(key=" new ")])
    with pytest.raises(ValueError, match="item_id is required"):
        reduce_events(old, [acquire(key=" ")])
