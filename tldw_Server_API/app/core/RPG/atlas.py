"""One regional map per session, independent of encounter movement."""

from dataclasses import replace
from typing import Any

from pydantic import Field, ValidationError

from .errors import RPGValidationError
from .models import RPGSnapshotState
from .progression import Command, Identifier

_COST = {".": 1, "^": 2, "~": 3}


class Region(Command):
    """Row-major map with a passable northwest starting cell."""

    atlas_id: Identifier
    terrain: list[str] = Field(min_length=2, max_length=20)


class Point(Command):
    """Zero-based coordinate."""

    x: int = Field(ge=0, lt=20)
    y: int = Field(ge=0, lt=20)


class Waypoint(Point):
    """One editable annotation per cell, private by default."""

    atlas_id: Identifier
    label: str = Field(min_length=1, max_length=60)
    note: str = Field(default="", max_length=400)
    public: bool = False


class Journey(Command):
    """An ordered walk from the last committed position."""

    atlas_id: Identifier
    route: list[Point] = Field(min_length=1, max_length=100)


def _cell(terrain: list[str], p: Point) -> str:
    """Reject off-map positions, including positions outside a short row."""
    if p.y >= len(terrain) or p.x >= len(terrain[p.y]):
        raise RPGValidationError("outside_atlas")
    return terrain[p.y][p.x]


def _start(data: Region) -> dict[str, Any]:
    """Initialize exploration exactly once to preserve persistent discoveries."""
    width = len(data.terrain[0])
    if (
        not 2 <= width <= 20
        or any(len(row) != width or set(row) - set(".~^#") for row in data.terrain)
        or data.terrain[0][0] == "#"
    ):
        raise RPGValidationError("invalid_terrain")
    return {
        **data.model_dump(),
        "position": {"x": 0, "y": 0},
        "route": [],
        "cost": 0,
        "discovered": ["0,0"],
        "marks": {},
    }


def _travel(atlas: dict[str, Any], journey: Journey) -> dict[str, Any]:
    """Validate every leg before replacing the snapshot."""
    previous = Point.model_validate(atlas["position"])
    explored = set(atlas["discovered"])
    total = atlas["cost"]
    for cell in journey.route:
        tile = _cell(atlas["terrain"], cell)
        if abs(previous.x - cell.x) + abs(previous.y - cell.y) != 1 or tile not in _COST:
            raise RPGValidationError("unreachable_cell")
        total += _COST[tile]
        explored.add(f"{cell.x},{cell.y}")
        previous = cell
    return {
        **atlas,
        **journey.model_dump(),
        "position": previous.model_dump(),
        "discovered": sorted(explored),
        "cost": total,
    }


def reduce_atlas(state: RPGSnapshotState, action: str, payload: dict[str, Any]) -> RPGSnapshotState:
    """Apply an owner operation without modifying older versions."""
    atlas = state.atlas
    try:
        if action == "atlas.set" and not atlas:
            return replace(state, atlas=_start(Region.model_validate(payload)))
        if not atlas or atlas["atlas_id"] != payload.get("atlas_id"):
            raise RPGValidationError("unknown_atlas")
        if action == "atlas.travel":
            return replace(state, atlas=_travel(atlas, Journey.model_validate(payload)))
        if action == "atlas.marked":
            mark = Waypoint.model_validate(payload)
            _cell(atlas["terrain"], mark)
            marks = {**atlas["marks"], f"{mark.x},{mark.y}": mark.model_dump()}
            return replace(state, atlas={**atlas, "marks": marks})
        raise RPGValidationError("atlas_already_set")
    except ValidationError as exc:
        raise RPGValidationError("invalid_atlas_command") from exc


def public_atlas(atlas: dict[str, Any]) -> dict[str, Any]:
    """Project visited terrain and public notes, with no hidden waypoint metadata."""
    known = set(atlas["discovered"])
    terrain = [
        "".join(tile if f"{x},{y}" in known else "?" for x, tile in enumerate(row))
        for y, row in enumerate(atlas["terrain"])
    ]
    marks = {
        key: {k: mark[k] for k in ("x", "y", "label", "note")}
        for key, mark in atlas["marks"].items()
        if key in known and mark["public"] is True
    }
    return {
        "atlas_id": atlas["atlas_id"],
        "terrain": terrain,
        "marks": marks,
        "position": atlas["position"],
        "cost": atlas["cost"],
        "route": atlas["route"],
    }
