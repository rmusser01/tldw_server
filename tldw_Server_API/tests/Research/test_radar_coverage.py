"""Offline RR-13 coverage checks with synthetic paper search captures."""

import json
from pathlib import Path

import pytest
from Helper_Scripts.research_radar_coverage import compare, main

pytestmark = pytest.mark.unit
SAMPLE = Path(__file__).with_name("fixtures") / "radar_coverage_simulated.json.example"


@pytest.fixture
def bundle() -> dict:
    """Load a fresh simulated comparison."""
    return json.loads(SAMPLE.read_text())


def test_cli_scores_unique_known_works_only(capsys: pytest.CaptureFixture) -> None:
    """Alias variants, revisions and repeats must not add extra recall."""
    main([str(SAMPLE)])
    report = json.loads(capsys.readouterr().out)
    assert report["provenance"] == "simulated"
    assert report["overall"] == {
        "known": 4,
        "baseline_recall": 0.5,
        "combined_recall": 0.75,
        "incremental_recall": 0.25,
        "unobserved": ["medRxiv"],
    }
    assert report["biomedical_preprints"]["incremental_recall"] == 0.5
    assert report["providers"]["firecrawl"]["unique"] == ["bioRxiv"]
    assert report["providers"]["arxiv"]["unique"] == ["math"]
    assert report["providers"]["openalex"]["unique"] == []


def test_hidden_page_and_full_rank_limit_cannot_prove_a_window(bundle: dict) -> None:
    """A full ranked response is inconclusive even without a truncation flag."""
    providers = compare(bundle)["providers"]
    assert providers["arxiv"]["missing_pages"] == [2]
    assert not providers["arxiv"]["complete"]
    candidate = providers["firecrawl"]
    assert candidate["rank_limit"] == 3 and "rank_limit_reached" in candidate["warnings"]
    assert candidate["missing_publication"] == 1 and not candidate["complete"]
    assert providers["openalex"]["complete"]


@pytest.mark.parametrize("basis", ["created", "updated"])
def test_index_dates_never_replace_publication(bundle: dict, basis: str) -> None:
    """Publication disagreement remains visible even on fully captured pages."""
    source = bundle["captures"]["openalex"]
    source["date_basis"] = basis
    source["pages"][0]["rows"][0].update(publication="2026-12-07", updated="2026-12-01")
    stats = compare(bundle)["providers"]["openalex"]
    assert stats["publication_mismatch"] == 1
    assert "non_publication_date" in stats["warnings"] and not stats["complete"]


def test_conflicting_ids_cannot_add_recall(bundle: dict) -> None:
    """A bridge between distinct frozen references gets no credit."""
    source = bundle["captures"]["openalex"]
    source["pages"][0]["rows"][0]["ids"]["arxiv"] = "2612.00002"
    stats = compare(bundle)["providers"]["openalex"]
    assert stats["recall"] == 0 and stats["conflicts"] == 1 and not stats["complete"]


@pytest.mark.parametrize(
    "problem", ["other_corpus", "missing_provider", "alias_collision", "replayed_page", "missing_rank"]
)
def test_reject_incomparable_inputs(bundle: dict, problem: str) -> None:
    """Reject mismatched captures and ambiguous denominators."""
    source = bundle["captures"]["firecrawl"]
    if problem == "other_corpus":
        source["corpus"] = "other"
    elif problem == "missing_provider":
        del bundle["captures"]["openalex"]
    elif problem == "alias_collision":
        bundle["works"]["duplicate"] = {"ids": {"arxiv": "2612.00001v2"}, "publication": "2026-12-02"}
    elif problem == "replayed_page":
        source["pages"] *= 2
    else:
        del source["rank_limit"]
    with pytest.raises(ValueError):
        compare(bundle)


def test_missing_ids_leave_uncertainty(bundle: dict) -> None:
    """No stable identity means a comparison is unresolved even with all pages."""
    bundle["captures"]["openalex"]["pages"][0]["rows"][0]["ids"] = {}
    stats = compare(bundle)["providers"]["openalex"]
    assert "unidentified_rows" in stats["warnings"] and not stats["complete"]


def test_provider_truncation_overrides_an_apparently_complete_page_set(bundle: dict) -> None:
    """An explicit partial response cannot demonstrate coverage."""
    bundle["captures"]["openalex"]["truncated"] = True
    stats = compare(bundle)["providers"]["openalex"]
    assert "truncated" in stats["warnings"] and not stats["complete"]
