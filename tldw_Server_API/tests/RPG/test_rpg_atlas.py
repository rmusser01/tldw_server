"""Regional exploration never changes the tactical board."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RPG.atlas import public_atlas, reduce_atlas
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState

pytestmark = pytest.mark.unit


def start():
    return reduce_atlas(
        RPGSnapshotState(board={"name": "keep"}), "atlas.set", {"atlas_id": "isles", "terrain": [".^#", "~.."]}
    )


@given(st.integers(min_value=1, max_value=25))
def test_costs_are_additive_and_exploration_persists(n):
    before = start()
    route = [{"x": 1, "y": 0}, {"x": 0, "y": 0}] * n
    after = reduce_atlas(before, "atlas.travel", {"atlas_id": "isles", "route": route})
    assert after.atlas["cost"] == 3 * n and after.atlas["route"] == route
    assert public_atlas(after.atlas)["terrain"] == [".^?", "???"]
    assert public_atlas(before.atlas)["terrain"] == [".??", "???"]
    assert after.for_continuation().atlas == after.atlas
    assert before.board == after.board == {"name": "keep"}


@pytest.mark.parametrize("route", [[], [(1, 1)], [(0, 0)], [(-1, 0)], [(1, 0), (2, 0)], [(0, 1), (0, 2)]])
def test_invalid_routes_are_atomic(route):
    state = start()
    with pytest.raises(RPGValidationError):
        reduce_atlas(state, "atlas.travel", {"atlas_id": "isles", "route": [{"x": x, "y": y} for x, y in route]})
    assert state.atlas["cost"] == 0
