"""Research Radar OpenAlex reconstruction and evidence through real adapters."""

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Research.discovery.adapters import OpenAlexDiscoveryAdapter
from tldw_Server_API.app.core.Research.discovery.catalog import default_source_catalog
from tldw_Server_API.app.core.Research.discovery.identity import normalize_and_merge_records
from tldw_Server_API.app.core.Third_Party import OpenAlex

pytestmark = pytest.mark.unit


def work(index: Any, license_name: str | None = "cc-by") -> dict[str, Any]:
    """Return a minimal work with an optional primary license."""
    return {
        "id": "https://openalex.org/W99",
        "doi": "https://doi.org/10.1234/water",
        "title": "Trial",
        "updated_date": "2026-12-10",
        "primary_location": {"license": license_name},
        "abstract_inverted_index": index,
    }


@given(st.binary(min_size=1, max_size=200))
def test_round_trip(choices: bytes) -> None:
    """Repeated words and reverse positions reconstruct in source order."""
    vocabulary = ("water", "saves", "土", "12%")
    tokens = [vocabulary[choice % len(vocabulary)] for choice in choices]
    index: dict[str, list[int]] = {}
    for pos in reversed(range(len(tokens))):
        index.setdefault(tokens[pos], []).append(pos)
    assert OpenAlex._normalize_openalex_work(work(index))["abstract"] == " ".join(tokens)


@pytest.mark.parametrize(
    "index",
    [
        {"a": [0, 0]},
        {"a": [-1]},
        {"a": [True]},
        {"a": [1.0]},
        {"a": [0], "b": [0]},
        {"a": [0, 2]},
        {"a": [10**12]},
        {"a": []},
        {"": [0]},
        {"a": "0"},
        ["a"],
        {"a": list(range(10001))},
        {"a" * 64001: [0]},
        {"x" * 2048: list(range(1024))},
    ],
)
def test_bad_index_preserves_metadata(index: Any) -> None:
    """Malformed indexes cannot leak partial text or discard the paper."""
    item = OpenAlex._normalize_openalex_work(work(index))
    assert item["abstract"] is None
    assert item["abstract_status"] == "invalid"
    assert item["doi"] == "10.1234/water"


@pytest.mark.parametrize("license_name", [None, "closed", "cc-by-nc-nd"])
def test_no_permission(license_name: str | None) -> None:
    """Unknown or unsupported rights keep only bibliographic metadata."""
    item = OpenAlex._normalize_openalex_work(work({"private": [0]}, license_name))
    assert item["abstract_status"] == "restricted"
    assert "private" not in str(item)


@pytest.mark.asyncio
async def test_discovery_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise provider mapping, adapter and DOI merge, including evidence lineage."""
    raw = work({"water": [2, 0], "saves": [1]})
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: {"results": [raw]})
    records = await OpenAlexDiscoveryAdapter().search(
        query="water", source=default_source_catalog().get_source("openalex"), limit=5, filters={}
    )
    merged = normalize_and_merge_records(records, catalog_version="sample")[0]
    assert merged.abstract == "water saves water"
    assert merged.updated_at == "2026-12-10"
    assert merged.merged_provenance[0].safe_metadata["abstract_locator"] == "abstract_inverted_index"
    assert merged.safe_metadata["abstract_status"] == "available"
    assert OpenAlex._normalize_openalex_work(work(None))["abstract_status"] == "missing"
