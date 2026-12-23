"""Validated advisory tariffs; never used to authorize or route speech requests."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

_RATE = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_DENOMINATOR_PLACES = {1: 0, 1000: 3, 1000000: 6}
# https://openrouter.ai/mistralai/voxtral-mini-tts-2603 documents the unit,
# not the amount to use. Do not infer the unit from the price or model family.
_OPENROUTER_CHARACTER_MODEL = "mistralai/voxtral-mini-tts-2603"


def _fixed_rate(value: Any, per: int) -> str | None:
    if not isinstance(value, str) or len(value) > 32 or not _RATE.fullmatch(value):
        return None
    fractional_digits = len(value.partition(".")[2].rstrip("0"))
    amount = Decimal(value)
    if fractional_digits + _DENOMINATOR_PLACES[per] > 12 or amount > 1000 * per:
        return None
    fixed = format(amount, "f")
    return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed


class GatewayTariff(BaseModel):
    """An atomic USD rate expressed in fixed-point notation."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True, strict=True)

    currency: Literal["USD"]
    basis: Literal["input_character", "input_token", "audio_second"]
    per: Literal[1, 1000, 1000000]
    rate: str

    @field_validator("per", mode="before")
    @classmethod
    def require_integer_denominator(cls, value: Any) -> Any:
        if type(value) is not int:
            raise ValueError("tariff denominator must be an integer")
        return value

    @field_validator("rate")
    @classmethod
    def normalize_rate(cls, value: str, info: ValidationInfo) -> str:
        fixed = _fixed_rate(value, info.data.get("per", 1))
        if fixed is None:
            raise ValueError("tariff rate must be a bounded, nonnegative fixed-point string")
        return fixed


@dataclass(frozen=True, slots=True)
class DiscoveredPrice:
    """Only the safe parts of a catalog rate, with no raw vendor fields."""

    status: Literal["comparable", "incomparable", "unknown"]
    reason: Literal["ambiguous_unit", "additional_charge", "invalid_rate"] | None = None
    tariff: GatewayTariff | None = None

    def public_quote(
        self, *, freshness: str, fetched_at: float | None,
        fresh_until: float | None, stale_until: float | None,
    ) -> dict[str, Any]:
        quote = {
            "status": self.status, "source": "openrouter", "freshness": freshness,
            "fetched_at": fetched_at, "fresh_until": fresh_until, "stale_until": stale_until,
        }
        if self.reason is not None:
            quote["reason"] = self.reason
        if self.tariff is not None:
            quote.update(self.tariff.model_dump())
        return quote


def parse_openrouter_speech_price(model: str, row: Mapping[str, Any]) -> DiscoveredPrice | None:
    """Classify a price from the official speech catalog without guessing billing units."""
    architecture = row.get("architecture")
    if not isinstance(architecture, Mapping) or architecture.get("output_modalities") != ["speech"]:
        return None
    if "pricing" not in row:
        return None
    pricing = row["pricing"]
    if not isinstance(pricing, Mapping):
        return DiscoveredPrice("unknown", "invalid_rate")
    # Any additional field may describe another charge or a pricing condition.
    if pricing.keys() - {"prompt", "completion"}:
        return DiscoveredPrice("incomparable", "additional_charge")
    prompt = _fixed_rate(pricing.get("prompt"), 1)
    completion = _fixed_rate(pricing.get("completion"), 1)
    if prompt is None or completion is None:
        return DiscoveredPrice("unknown", "invalid_rate")
    # A completion-only tariff on another model may charge per second.
    # Multiple charge components are not comparable regardless of the unit.
    confirmed_character_unit = model == _OPENROUTER_CHARACTER_MODEL
    if completion != "0" and (confirmed_character_unit or prompt != "0"):
        return DiscoveredPrice("incomparable", "additional_charge")
    if not confirmed_character_unit:
        return DiscoveredPrice("unknown", "ambiguous_unit")
    return DiscoveredPrice(
        "comparable", tariff=GatewayTariff(currency="USD", basis="input_character", rate=prompt, per=1),
    )


def configured_price_quote(tariff: GatewayTariff | None) -> dict[str, Any]:
    """Project an explicit replacement or suppression, independent of the cache."""
    timestamps = {"fetched_at": None, "fresh_until": None, "stale_until": None}
    if tariff is None:
        return {
            **timestamps, "status": "unknown", "source": "unavailable", "freshness": "unavailable",
            "reason": "suppressed",
        }
    return {
        **tariff.model_dump(), **timestamps,
        "status": "comparable" if tariff.basis == "input_character" else "incomparable",
        "source": "configuration", "freshness": "configured",
    }
