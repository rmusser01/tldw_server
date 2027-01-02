"""Read-only consistency checks for the local Research Radar pilot worksheet."""

from __future__ import annotations

import csv
import re
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field

DAYS = 30
DAILY_FIELDS = (
    "day",
    "local_date",
    "due_slots",
    "missed_slots",
    "overdue_warnings",
    "oldest_pending_minutes",
    "judged_lists",
    "relevant",
    "smaller_lists",
    "incomplete_lists",
    "missing_judgments",
    "delivered",
    "repeated",
    "denied_handoffs",
    "provider_requests",
    "model_attempts",
    "cost",
    "incident_reference",
)

TOTAL_FIELDS = (
    "judged_lists",
    "relevant",
    "smaller_lists",
    "incomplete_lists",
    "missing_judgments",
    "delivered",
    "repeated",
)


class Enrollment(BaseModel):
    """Require explicit scope and decisions without exposing private fields in errors."""

    model_config = ConfigDict(strict=True, str_strip_whitespace=True, str_min_length=1, hide_input_in_errors=True)

    status: Literal["completed"]
    days: int
    consent: bool
    consent_reference: str
    withdrawal_procedure: str
    launch_approved: bool
    candidate_revision: str
    first_local_date: str
    local_time: str = Field(pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")
    time_zone: str
    disciplines: list[str]
    search_references: list[str]
    indexing_window_days: int = Field(ge=0)
    approved_providers: list[str] = Field(min_length=1)
    approved_budget: int | Decimal = Field(ge=0, allow_inf_nan=False)
    currency: str = Field(pattern="^[A-Z]{3}$")
    model_calls: bool

    def start(self, counts: dict[str, Any]) -> date:
        """Check that the closed window matches the scope of the reported counts."""
        if not self.consent or not self.launch_approved or self.days != DAYS or counts["observed_days"] != DAYS:
            raise ValueError("Incomplete enrollment")
        distinct = {name.casefold() for name in self.disciplines}
        if len(distinct) < 2 or len(distinct) != counts["disciplines"] or len(set(self.search_references)) < 2:
            raise ValueError("Incomplete scope")
        try:
            zone = ZoneInfo(self.time_zone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("Unknown zone") from exc
        start = date.fromisoformat(self.first_local_date)
        if start + timedelta(days=DAYS - 1) > datetime.now(zone).date():
            raise ValueError("Future observations")
        return start


def reconcile(folder: Path, plan: Enrollment, counts: dict[str, Any]) -> None:
    """Reconcile additive daily totals only. Reference recall and audits are independent."""
    start = plan.start(counts)
    totals = dict.fromkeys(TOTAL_FIELDS, 0)
    cost = Decimal(0)
    with (folder / "daily.csv").open(encoding="utf-8", newline="") as ledger:
        reader = csv.DictReader(ledger, strict=True)
        if tuple(reader.fieldnames or ()) != DAILY_FIELDS:
            raise ValueError("Incorrect columns")
        for day in range(1, DAYS + 1):
            row = next(reader, None)
            if not row or None in row or None in row.values() or row["day"] != str(day):
                raise ValueError("Missing day")
            if row["local_date"] != (start + timedelta(days=day - 1)).isoformat():
                raise ValueError("Incorrect day")
            daily = {}
            for key in DAILY_FIELDS[2:-2]:
                if not re.fullmatch("[0-9]+", row[key]):
                    raise ValueError("Missing daily count")
                daily[key] = int(row[key])
            lists = daily["judged_lists"] + daily["incomplete_lists"] + daily["smaller_lists"]
            if (
                not daily["due_slots"]
                or (not lists and not daily["missed_slots"])
                or daily["missed_slots"] > daily["due_slots"]
                or daily["relevant"] > 10 * daily["judged_lists"]
                or not daily["incomplete_lists"] <= daily["missing_judgments"] <= 10 * daily["incomplete_lists"]
                or daily["repeated"] > daily["delivered"]
                or (daily["model_attempts"] and not plan.model_calls)
            ):
                raise ValueError("Inconsistent day")
            for key in totals:
                totals[key] += daily[key]
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", row["cost"]):
                raise ValueError("Missing daily cost")
            cost += Decimal(row["cost"])
        if next(reader, None) is not None or any(counts[key] != value for key, value in totals.items()):
            raise ValueError("Inconsistent totals")
    if cost > plan.approved_budget and not counts["unapproved_spend"]:
        raise ValueError("Unreported budget overrun")
