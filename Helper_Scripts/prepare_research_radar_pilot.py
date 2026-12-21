"""Prepare a paused, private Research Radar pilot worksheet. No server or provider calls."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from Helper_Scripts.research_radar_pilot import Pilot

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

GUIDE = """# Research Radar · paused

This folder is an offline worksheet. No participant is enrolled and no start date,
monitor, delivery or provider request has been scheduled. Editing files here
cannot activate a monitor.

1. Keep this folder private. Use opaque references to local records. Keep names,
   credentials, queries, excerpts and individual judgments outside it.
2. Review the candidate decision record in Docs/Runbooks/research_radar.md.
   Complete enrollment.json only after informed opt-in. Record a way to withdraw,
   two disciplines and their dated reference searches, approved provider scope,
   budget and currency, indexing window, local time and IANA zone. Confirm the
   cost ceiling, including any free usage. Keep model calls and add-ons disabled.
3. Obtain a separate launch decision. Use the isolated deployment's Watchlists
   preview and confirmation for each approved monitor. Exclude initial history.
   Day 1 is the first agreed local collection day after the baseline.
4. Use daily.csv for 30 consecutive local dates. Aggregate across enrolled lists.
   Record small and incompletely judged lists separately. Leave unknowns blank.
   Investigate missed slots. Stop for any incident in the runbook, withdrawal
   or unapproved spending. Pause monitors and reconcile outstanding work.
5. At close, deduplicate reference works across days and separate provider misses
   from pipeline losses. Adjudicate a double review of at least 100 claims.
   Complete counts.json per the runbook and set kind to measured only with real
   evidence. Never replace unknown counts with zero. From the repository root run
   python -m Helper_Scripts.research_radar_pilot /path/to/counts.json
   Review limitations and incidents before considering any expansion.
"""


def prepare(folder: Path) -> None:
    """Create an exclusive local folder. Never reuse a directory containing decisions."""
    folder.mkdir(mode=0o700, exist_ok=False)
    plan = {
        "status": "paused",
        "days": DAYS,
        "consent": False,
        "consent_reference": None,
        "withdrawal_procedure": None,
        "candidate_revision": None,
        "first_local_date": None,
        "local_time": None,
        "time_zone": None,
        "disciplines": [None, None],
        "search_references": [None, None],
        "indexing_window_days": None,
        "approved_providers": [],
        "approved_budget": None,
        "currency": None,
        "model_calls": False,
        "launch_approved": False,
    }
    for name, data in (("enrollment", plan), ("counts", dict.fromkeys(Pilot.model_fields))):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    with (folder / "daily.csv").open("x", encoding="utf-8", newline="") as handle:
        ledger = csv.DictWriter(handle, fieldnames=DAILY_FIELDS)
        ledger.writeheader()
        ledger.writerows({"day": day} for day in range(1, DAYS + 1))
    (folder / "README.md").write_text(GUIDE, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Initialize a new directory without reading or updating any existing pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(".research-radar-pilot"))
    args = parser.parse_args(argv)
    try:
        prepare(args.folder)
    except FileExistsError:
        parser.error("Choose a new directory. Existing pilot files have not been changed.")
    print("Prepared 30 blank days. Collection remains paused.")


if __name__ == "__main__":
    main()
