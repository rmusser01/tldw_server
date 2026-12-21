"""Offline tests for the Research Radar PRD pilot measurements."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from Helper_Scripts.research_radar_pilot import assess, main
from hypothesis import given
from hypothesis import strategies as st

pytestmark = pytest.mark.unit
SAMPLE = Path(__file__).parent / "fixtures/radar_pilot_simulated.json.example"


def pilot(**updates: int) -> dict:
    """Return an independent copy of the illustrative counts, marked as a measured test case."""
    return dict(json.loads(SAMPLE.read_text(encoding="utf-8")), kind="measured", **updates)


def test_example_cannot_clear_a_pilot(capsys):
    """Print a useful report without conflating simulated and measured outcomes."""
    main([str(SAMPLE)])
    report = json.loads(capsys.readouterr().out)
    assert report["limitations"] == ["simulated"]
    assert report["metrics"]["recall"] == {"numerator": 85, "denominator": 100, "met": True}
    assert report["metrics"]["precision_at_ten"] == {"numerator": 140, "denominator": 200, "met": True}
    assert report["counts"]["smaller_lists"] == 8
    assert report["counts"]["missing_judgments"] == 4


@pytest.mark.parametrize(
    ("metric", "field", "limit", "expected"),
    [
        ("recall", "pipeline_misses", 6, False),
        ("precision_at_ten", "relevant", 139, False),
        ("repeat_rate", "repeated", 1, False),
        ("repeat_rate", "repeated", 0, True),
        ("unsupported_rate", "unsupported", 5, False),
        ("unsupported_rate", "unsupported", 4, True),
    ],
)
def test_exact_thresholds(metric, field, limit, expected):
    """The two minimums are inclusive and both upper limits are strict."""
    assert assess(pilot(**{field: limit}))["metrics"][metric]["met"] is expected


def test_unmeasured_is_never_perfect_or_zero():
    """Show missing samples even when there were no reported incidents."""
    report = assess(
        pilot(
            observed_days=1,
            disciplines=1,
            eligible=0,
            provider_misses=0,
            pipeline_misses=0,
            judged_lists=0,
            relevant=0,
            delivered=0,
            audited=0,
            unsupported=0,
        )
    )
    assert all(metric["met"] is None for metric in report["metrics"].values())
    assert set(report["limitations"]) == {"short_pilot", "single_discipline", "small_audit"}


def test_incidents_survive_good_average_scores():
    """An owner disclosure and a second confirmed send are independent of repeated work rates."""
    report = assess(pilot(disclosures=1, duplicate_sends=2))
    assert all(item["met"] for item in report["metrics"].values())
    assert report["incidents"] == {"disclosures": 1, "duplicate_sends": 2}


@pytest.mark.parametrize(
    "change",
    [
        {"pipeline_misses": 91},
        {"relevant": 201},
        {"repeated": 101},
        {"unsupported": 101},
        {"eligible": True},
        {"audited": -1},
        {"query": "private"},
        {"observed_days": 31},
        {"missing_judgments": 1},
        {"missing_judgments": 21},
    ],
)
def test_reject_inconsistent_or_sensitive_counts(change):
    """Refuse impossible denominators and extraneous fields."""
    with pytest.raises(ValueError):
        assess(pilot() | change)


@given(st.integers(0, 100))
def test_moving_losses_between_provider_and_pipeline_preserves_recall(provider_misses: int):
    """The two mutually exclusive categories account for the entire reference set."""
    counts = pilot(provider_misses=provider_misses, pipeline_misses=100 - provider_misses)
    assert assess(counts)["metrics"]["recall"]["numerator"] == 0


def test_cli_rejects_duplicate_counts_without_echoing_the_bundle(tmp_path, capsys):
    """A repeated key cannot erase incidents, even if its final value looks harmless."""
    bundle = tmp_path / "local.json"
    bundle.write_text('{"disclosures":"private example",' + json.dumps(pilot())[1:], encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main([str(bundle)])
    assert error.value.code == 2
    assert "private example" not in capsys.readouterr().err


def test_prepared_pilot_cannot_start_or_claim_observations(tmp_path):
    """Keep live scope unset and reserve all 30 days without counting missing data as zero."""
    from Helper_Scripts.prepare_research_radar_pilot import prepare

    folder = tmp_path / "private"
    prepare(folder)
    plan = json.loads((folder / "enrollment.json").read_text())
    assert plan["status"] == "paused"
    assert plan["consent"] is False
    assert plan["first_local_date"] is None
    assert plan["approved_providers"] == []
    assert plan["approved_budget"] is None
    assert not any(plan["search_references"])
    with (folder / "daily.csv").open(newline="") as ledger:
        days = list(csv.DictReader(ledger))
    assert [day["day"] for day in days] == [str(i) for i in range(1, 31)]
    assert all(not value for row in days for key, value in row.items() if key != "day")
    counts = json.loads((folder / "counts.json").read_text())
    assert set(counts) == set(pilot())
    assert all(value is None for value in counts.values())
    with pytest.raises(ValueError):
        assess(counts)
    assert assess(counts | pilot())["metrics"]["recall"]["met"] is True


def test_pilot_command_never_overwrites_local_decisions(tmp_path, capsys):
    """Refuse an existing directory before writing anything to it."""
    from Helper_Scripts.prepare_research_radar_pilot import main as prepare_command

    folder = tmp_path / "private"
    prepare_command([str(folder)])
    record = folder / "enrollment.json"
    record.write_text("owner decision", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        prepare_command([str(folder)])
    assert error.value.code == 2
    assert record.read_text() == "owner decision"
    assert "owner decision" not in capsys.readouterr().err
