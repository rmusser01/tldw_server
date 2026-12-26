"""Offline tests for the RR-08 journal provider decision."""

import json
from pathlib import Path

import pytest
from Helper_Scripts.research_radar_journal_coverage import compare, main
from hypothesis import given
from hypothesis import strategies as st

pytestmark = pytest.mark.unit
SAMPLE = Path(__file__).with_name("fixtures") / "radar_journals_simulated.json.example"


@pytest.fixture
def pilot() -> dict:
    """Exercise the captured-data branch without contacting a provider."""
    bundle = {**json.loads(SAMPLE.read_text()), "provenance": "captured"}
    bundle["doaj_budget"]["requests"] = 31
    for source in bundle["captures"].values():
        source["searches"] += [
            {"day": f"2026-11-{day:02}", "total": 0, "pages": [{"number": 1, "status": 200, "rows": []}]}
            for day in range(1, 30)
        ]
    return bundle


def test_sample_reports_papers_once_and_separates_pipeline_loss(capsys):
    """One additional DOI with two ISSNs cannot count twice or justify rollout."""
    main([str(SAMPLE)])
    report = json.loads(capsys.readouterr().out)
    assert "simulated" in report["blockers"]
    assert report["providers"]["doaj"]["days"] == 1
    assert report["overall"] == {
        "known": 4,
        "baseline_recall": 0.5,
        "combined_recall": 0.75,
        "incremental_recall": 0.25,
        "baseline_misses": ["c", "d"],
        "pipeline_losses": ["b"],
        "overlap": ["a"],
        "added": ["c"],
        "unobserved": ["d"],
    }
    assert report["journals"]["2434-561X"]["incremental_recall"] == 0.5
    assert report["providers"]["doaj"]["requests"] == 2
    assert report["providers"]["arxiv"]["observed"] == ["a", "b"]
    assert not report["ready_for_review"]


def test_baseline_can_be_measured_before_candidate_capture(pilot):
    """Unknown gain is distinguishable from measured zero gain."""
    del pilot["captures"]["doaj"]
    del pilot["doaj_budget"]
    report = compare(pilot)
    assert report["overall"]["baseline_misses"] == ["c", "d"]
    assert report["overall"]["incremental_recall"] is None
    assert "missing_doaj" in report["blockers"]


def test_only_complete_in_budget_gain_is_reviewable(pilot):
    """An exact budget is sufficient for human review only."""
    pilot["doaj_budget"]["cost_micros"] = 100
    assert compare(pilot)["ready_for_review"]
    pilot["captures"]["openalex"]["searches"][0]["pages"][0]["rows"][0]["ids"]["doi"] = "10.1234/c"
    assert compare(pilot)["blockers"] == ["no_incremental_coverage"]


@pytest.mark.parametrize("field,value", [("requests", 1), ("cost_micros", 99)])
def test_incremental_budget(pilot, field, value):
    """Costs use integer micro-units with no rounding at the threshold."""
    pilot["doaj_budget"][field] = value
    assert "over_budget" in compare(pilot)["blockers"]
    pilot.pop("doaj_budget")
    assert "missing_budget" in compare(pilot)["blockers"]


def test_rate_limit_counts_even_if_a_later_attempt_succeeds(pilot):
    """A retry cannot hide either an extra billable attempt or a provider limit."""
    pilot["captures"]["doaj"]["searches"][0]["pages"].insert(1, {"number": 2, "status": 429, "rows": []})
    report = compare(pilot)
    assert report["providers"]["doaj"]["requests"] == 32
    assert "rate_limited" in report["providers"]["doaj"]["warnings"]
    assert {"incomplete_doaj", "over_budget"} <= set(report["blockers"])


@pytest.mark.parametrize("source", ["arxiv", "openalex", "doaj"])
@pytest.mark.parametrize("issue", ["missing", "short", "truncated", "server_error", "replay"])
def test_incomplete_sources_cannot_prove_incremental_recall(pilot, source, issue):
    """A provider omission and an incomplete comparison must stay distinguishable."""
    capture = pilot["captures"][source]
    pages = capture["searches"][0]["pages"]
    if issue == "missing":
        pages.pop()
    elif issue == "short":
        pages[-1]["rows"].pop()
    elif issue == "truncated":
        capture["truncated"] = True
    elif issue == "server_error":
        pages[-1].update(status=503, rows=[])
    else:
        pages.append(pages[0])
    assert f"incomplete_{source}" in compare(pilot)["blockers"]


def test_verified_empty_page_is_not_missing(pilot):
    """Zero results still need one successful page."""
    source = pilot["captures"]["doaj"]
    source["searches"][0].update(total=0, pages=[{"number": 1, "status": 200, "rows": []}])
    assert compare(pilot)["blockers"] == ["no_incremental_coverage"]
    source["searches"][0]["pages"].clear()
    assert "incomplete_doaj" in compare(pilot)["blockers"]


@pytest.mark.parametrize("kind", ["doi", "issn", "conflict", "unknown"])
def test_unverified_article_never_receives_credit(pilot, kind):
    """Missing identifiers, a conflicting preprint or an unrelated journal cannot bridge works."""
    capture = pilot["captures"]["doaj"]
    capture["searches"][0].update(total=2, pages=capture["searches"][0]["pages"][:1])
    row = capture["searches"][0]["pages"][0]["rows"][1]
    if kind == "doi":
        row["ids"] = {}
    elif kind == "issn":
        row["issns"] = []
    elif kind == "conflict":
        row["ids"]["arxiv"] = "2611.00001"
    else:
        row["issns"] = ["0378-5955"]
    report = compare(pilot)
    assert not report["overall"]["added"]
    assert "incomplete_doaj" in report["blockers"]


@pytest.mark.parametrize("problem", ["shared", "bad_issn", "doi", "different", "committed", "outside", "size", "date"])
def test_reject_invalid_or_incomparable_input(pilot, problem):
    """Fail closed on malformed references and mismatched search definitions."""
    capture = pilot["captures"]["doaj"]
    if problem == "shared":
        pilot["works"]["d"]["ids"]["doi"] = "doi:10.1234/C"
    elif problem == "bad_issn":
        pilot["works"]["d"]["issns"] = ["0378-5954"]
    elif problem == "doi":
        capture["searches"][0]["pages"][0]["rows"][0]["ids"]["doi"] = "untrusted/10.1234/a"
    elif problem == "different":
        capture["corpus"] = "another-window"
    elif problem == "committed":
        pilot["committed"].append("d")
    elif problem == "outside":
        pilot["works"]["d"]["publication"] = "2026-12-03"
    elif problem == "size":
        capture["page_size"] = True
    else:
        pilot["start"] = 123
    with pytest.raises(ValueError):
        compare(pilot)


def test_insufficient_window_and_disciplines(pilot):
    """Short or single-discipline samples are descriptive only."""
    pilot["start"] = "2026-11-02"
    for capture in pilot["captures"].values():
        capture["searches"].pop(1)
    pilot["works"]["a"]["publication"] = "2026-11-02"
    for row in pilot["works"].values():
        row["discipline"] = "Physics "
    assert set(compare(pilot)["blockers"]) == {"short_pilot", "single_discipline"}


@given(st.integers(1, 50))
def test_more_duplicate_rows_never_increase_gain(count):
    """Repeated DOIs across pages leave the numerator invariant."""
    bundle = json.loads(SAMPLE.read_text())
    source = bundle["captures"]["doaj"]
    source["page_size"] = count + 2
    source["searches"][0].update(total=2 + count, pages=source["searches"][0]["pages"][:1])
    rows = source["searches"][0]["pages"][0]["rows"]
    rows.extend([rows[-1]] * count)
    assert compare(bundle)["overall"]["incremental_recall"] == 0.25


def test_cli_does_not_echo_untrusted_capture(tmp_path, capsys):
    """A rejected bundle must not print provider data."""
    path = tmp_path / "bad.json"
    path.write_text('{"PRIVATE": "secret"}')
    with pytest.raises(SystemExit):
        main([str(path)])
    assert "PRIVATE" not in capsys.readouterr().err


def test_one_backfill_is_not_a_month_of_matched_daily_searches():
    """Changing provenance alone must never qualify the example for review."""
    bundle = json.loads(SAMPLE.read_text())
    bundle["provenance"] = "captured"
    report = compare(bundle)
    assert "incomplete_doaj" in report["blockers"]
    assert "missing_days" in report["providers"]["doaj"]["warnings"]


def test_duplicate_day_cannot_cover_an_omission(pilot):
    """Only distinct dates within the frozen period count toward coverage."""
    searches = pilot["captures"]["arxiv"]["searches"]
    searches[2]["day"] = searches[1]["day"]
    with pytest.raises(ValueError):
        compare(pilot)


def test_conflicting_journals_cannot_be_combined(pilot):
    """An identifier from a second known journal makes the row ambiguous."""
    row = pilot["captures"]["doaj"]["searches"][0]["pages"][0]["rows"][1]
    row["issns"].append("0378-5955")
    assert compare(pilot)["providers"]["doaj"]["conflicts"] == 1


def test_duplicate_json_key_is_not_a_valid_capture(tmp_path):
    """A repeated key must not replace a failed attempt or a cost cap."""
    path = tmp_path / "repeated.json"
    path.write_text(SAMPLE.read_text().replace('"requests": 2', '"requests": 1, "requests": 2'))
    with pytest.raises(SystemExit):
        main([str(path)])


def test_unverified_alias_cannot_hide_baseline_overlap(pilot):
    """An uncurated arXiv bridge could turn a baseline hit into apparent DOAJ gain."""
    baseline = pilot["captures"]["arxiv"]["searches"][0]
    baseline["pages"][0]["rows"][1]["ids"] = {"arxiv": "2611.00003v2"}
    candidate = pilot["captures"]["doaj"]["searches"][0]
    candidate["pages"][0]["rows"][1]["ids"]["arxiv"] = "2611.00003"
    report = compare(pilot)
    assert not report["ready_for_review"]
    assert "unverified_alias" in report["providers"]["doaj"]["warnings"]
