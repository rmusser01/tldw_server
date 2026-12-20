"""Strict, model-free interpretations of a single recorded die."""

from dataclasses import asdict
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.errors import RPGValidationError


class OracleInput(BaseModel):
    """Only the question and parameters come from the client."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Question(OracleInput):
    """Percentile yes/no check with an adjustable chance of twists."""

    kind: Literal["question"]
    prompt: str = Field(min_length=1, max_length=500)
    chance: int = Field(ge=5, le=95)
    chaos: int = Field(ge=1, le=9)


class Scene(OracleInput):
    """Check whether the next scene changes."""

    kind: Literal["scene"]
    chaos: int = Field(ge=1, le=9)


class RandomTable(OracleInput):
    """One equally weighted entry per face."""

    kind: Literal["table"]
    entries: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(min_length=2, max_length=100)


Oracle = Annotated[Question | Scene | RandomTable, Field(discriminator="kind")]


def resolve_oracle(spec: Oracle, expression: str, roller: DiceRoller) -> dict[str, Any]:
    """Bind the die to the question and store enough data to replay without rolling."""
    sides = len(spec.entries) if isinstance(spec, RandomTable) else 10 if isinstance(spec, Scene) else 100
    if expression != f"1d{sides}":
        raise RPGValidationError("oracle_die_mismatch")
    roll = roller.roll(expression)
    die = roll.total
    result = asdict(roll)
    result["oracle"] = spec.model_dump()
    if isinstance(spec, RandomTable):
        answer = spec.entries[die - 1]
    elif isinstance(spec, Scene):
        answer = "As expected"
        if die <= spec.chaos:
            answer = "Altered" if die % 2 else "Interrupted"
    else:
        odds = min(95, max(5, spec.chance + (spec.chaos - 5) * 5))
        result["odds"] = odds
        if die <= odds:
            answer = "Exceptional yes" if die <= odds // 5 else "Yes"
        else:
            answer = "Exceptional no" if die > 100 - (100 - odds) // 5 else "No"
        if die % 11 == 0 and die // 11 <= spec.chaos:
            answer += " · Twist"
    result["answer"] = answer
    return result
