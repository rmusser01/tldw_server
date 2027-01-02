"""Replayable terrain and token changes. Guest admission belongs to PartyService."""

from copy import deepcopy
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState


class _Position(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    actor_id: str = Field(min_length=1, max_length=120)
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class _Token(_Position):
    label: str = Field(min_length=1, max_length=40)
    hidden: bool


class _Move(_Position):
    board_id: str = Field(min_length=1, max_length=120)


class _Board(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    board_id: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=80)
    width: int = Field(ge=3, le=20)
    height: int = Field(ge=3, le=20)
    terrain: list[str] = Field(max_length=20)
    tokens: list[_Token] = Field(max_length=50)


def reduce_board(snapshot: RPGSnapshotState, action: str, payload: dict[str, Any]) -> RPGSnapshotState:
    """Validate both whole-map edits and individual moves against the same bounds."""
    try:
        if action == "board.set":
            board = _Board.model_validate(payload)
            if (
                not board.name.strip() or len(board.terrain) != board.height
                or any(len(row) != board.width or set(row) - set(".~^#") for row in board.terrain)
                or len({t.actor_id for t in board.tokens}) != len(board.tokens)
                or any(t.actor_id not in snapshot.actors or not t.label.strip()
                       or t.x >= board.width or t.y >= board.height for t in board.tokens)
            ):
                raise RPGValidationError("invalid_board")
            return replace(snapshot, board=board.model_dump())

        move = _Move.model_validate(payload)
        updated = deepcopy(snapshot.board)
        if (updated.get("board_id") != move.board_id
                or move.x >= updated["width"] or move.y >= updated["height"]):
            raise RPGValidationError("invalid_board_position")
        for token in updated["tokens"]:
            if token["actor_id"] == move.actor_id:
                token.update(x=move.x, y=move.y)
                return replace(snapshot, board=updated)
        raise RPGValidationError("board_token_missing")
    except ValidationError as exc:
        raise RPGValidationError("invalid_board_payload") from exc
