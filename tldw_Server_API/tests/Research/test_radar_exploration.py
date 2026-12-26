"""Identity, bounded expansion and publication links for the Research Index."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

pytestmark = pytest.mark.unit


def paper(key, primary, **extra):
    return {"paperId": key, "primaryId": primary, "title": "Study " + key, **extra}


def response(items):
    return {"success": True, "results": items, "poolSize": len(items), "truncated": False}


@pytest.mark.parametrize(
    ("aliases", "expected"),
    [
        ({"arxiv": "2401.01234v2", "doi": "10.1222/ABC"}, "arxiv:2401.01234"),
        ({"arxiv": "hep-th/1234567v1"}, "arxiv:hep-th/1234567"),
        ({"openalex": "W1", "doi": "10.1234/Ab_c"}, "doi:10.1234/ab_c"),
        ({"pmcid": "123"}, "pmcid:PMC123"),
        ({"pmid": "98765"}, "pmid:98765"),
        ({"doi": "10.1234/../key", "pmid": "-1"}, None),
        ({"openalex": "W1"}, None),
    ],
)
def test_seed_from_retained_identifiers(aliases, expected):
    from tldw_Server_API.app.core.Research.discovery.exploration import seed_id

    assert seed_id(aliases) == expected


def test_dedupe_by_any_alias_preserves_rank_and_rejects_self_links():
    from tldw_Server_API.app.core.Research.discovery.exploration import normalize_related

    raw = response(
        [
            paper("1", "arxiv:2401.12345v2", ids={"doi": ["10.1234/seed"]}),
            paper("2", "doi:10.1234/Good", ids={"pmid": ["123"]}, score=0.52, url="javascript:alert(1)"),
            paper("3", "pmid:123", ids={"pmcid": ["PMC456"]}),
            paper("4", "pmcid:PMC456"),
            paper("2", "pmid:987"),
            paper("5", "arxiv:2401.22222"),
        ]
    )
    data = normalize_related(raw, {"doi": "10.1234/SEED"}, limit=10)
    assert [i["paper_id"] for i in data["items"]] == ["2", "5"]
    assert data["items"][0]["url"] == "https://doi.org/10.1234/good"
    assert data["items"][1]["url"] == "https://arxiv.org/abs/2401.22222"
    assert data["pool_size"] == 6 and not data["truncated"]


def test_malformed_and_overflow_candidates_are_partial_without_echoing_untrusted_fields():
    from tldw_Server_API.app.core.Research.discovery.exploration import normalize_related

    raw = response(
        [None, paper("1", "doi:10.1234/../../foo"), paper("2", "pmcid:PMC3", score=math.inf), paper("3", "pmid:123")]
    )
    data = normalize_related(raw, {}, limit=1)
    assert data["truncated"]
    assert data["items"] == [
        {
            "paper_id": "2",
            "primary_id": "pmcid:PMC3",
            "title": "Study 2",
            "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3/",
            "score": None,
        }
    ]


@pytest.mark.parametrize("bad", [{"success": False}, {"results": "bad"}, {"poolSize": True}, {"truncated": 0}])
def test_malformed_provider_envelope_does_not_look_like_success(bad):
    from tldw_Server_API.app.core.Research.discovery.exploration import normalize_related

    with pytest.raises(ValueError):
        normalize_related({**response([]), **bad}, {}, limit=10)


@given(st.lists(st.integers(1, 50), max_size=40), st.integers(1, 20))
def test_provider_order_and_bound(values, limit):
    from tldw_Server_API.app.core.Research.discovery.exploration import normalize_related

    raw = response([paper(str(key), f"pmid:{key}") for key in values])
    data = normalize_related(raw, {"pmid": "3"}, limit=limit)
    assert [r["paper_id"] for r in data["items"]] == list(dict.fromkeys(str(k) for k in values if k != 3))[:limit]


def test_undisplayable_alias_bridge_still_excludes_seed_and_duplicate():
    """Losing display metadata must never split known identities."""
    from tldw_Server_API.app.core.Research.discovery.exploration import normalize_related

    raw = response(
        [
            paper("1", "arxiv:2401.12345"),
            paper("2", "pmid:123"),
            paper("3", "pmcid:PMC456"),
            {"paperId": "1", "primaryId": "doi:10.1234/seed"},
            {"paperId": "3", "primaryId": "pmid:123", "title": " "},
        ]
    )
    result = normalize_related(raw, {"doi": "10.1234/seed"}, limit=10)
    assert [item["paper_id"] for item in result["items"]] == ["2"]
    assert result["truncated"]
