"""Offline integration tests for the single-page Research Radar contract."""

from datetime import date
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import ValidationError

from tldw_Server_API.app.core.exceptions import ThirdPartyHTTPStatusError
from tldw_Server_API.app.core.Research.discovery.monitoring import DiscoveryMonitor, MonitoringQuery
from tldw_Server_API.app.core.Research.discovery.service import ResearchDiscoveryService
from tldw_Server_API.app.core.Third_Party import Arxiv, OpenAlex

pytestmark = pytest.mark.unit
KEY = Fernet.generate_key()


def query(**kwargs: Any) -> MonitoringQuery:
    """Build an inclusive three-day window."""
    return MonitoringQuery(
        **{
            "text": "water saving",
            "provider": "openalex",
            "page_size": 2,
            "start": date(2026, 10, 1),
            "end": date(2026, 10, 3),
            **kwargs,
        }
    )


def response(*ids: int, total: int = 3) -> dict[str, Any]:
    """Build a counted provider page with stable publication identifiers."""
    return {
        "meta": {"count": total},
        "results": [
            {
                "id": f"https://openalex.org/W{i}",
                "doi": f"10.1234/work{i}",
                "title": f"Work {i}",
                "publication_date": "2026-10-02",
                "primary_location": {"license": "cc-by"},
                "abstract_inverted_index": {"water": [0]},
            }
            for i in ids
        ],
    }


@pytest.fixture
def monitor() -> DiscoveryMonitor:
    """A preview must never reach the interactive snapshot store."""
    return ResearchDiscoveryService(db_factory=lambda owner: pytest.fail("snapshot write")).monitoring(KEY)


@pytest.mark.parametrize(
    "changes",
    [
        {"provider": "crossref"},
        {"provider": "arxiv", "cites": "W1"},
        {"cites": "W1,other:W2"},
        {"cites": "W1", "issn": "0028-0836"},
        {"provider": "arxiv", "issn": "0028-0836"},
        {"category": "cs.AI"},
        {"provider": "arxiv", "category": "cs.AI OR all:*"},
        {"author": "A. Lee"},
        {"orcid": "0000-0002-1825-0098"},
        {"issn": "0028-0837"},
        {"page_size": 101},
        {"page_size": True},
        {"text": " "},
        {"text": 'a" OR cat:cs.AI'},
        {"start": "2026-11-01"},
        {"end": "2030-01-01"},
    ],
)
def test_invalid_filters_are_never_dropped(changes: dict[str, Any]) -> None:
    """Reject unsupported combinations before provider access."""
    with pytest.raises(ValidationError):
        query(**changes)


async def test_pages_are_bound_and_replayable(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """A continuation cannot change owner, page size, date, provider or terms."""
    calls = []

    def fetch(**kwargs: Any) -> dict[str, Any]:
        params = kwargs["params"]
        calls.append(params)
        return response(1, 2) if params["page"] == 1 else response(3)

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    first = await monitor.page("owner", query())
    assert first.status == "more" and len(first.results) == 2
    assert first.results[0].abstract == "water"
    assert calls[0]["sort"] == "publication_date:desc"
    assert "from_publication_date:2026-10-01" in calls[0]["filter"]
    assert "to_publication_date:2026-10-03" in calls[0]["filter"]
    token = first.continuation
    assert token is not None
    for owner, criteria, cursor in [
        ("other", query(), token),
        ("owner", query(text="other"), token),
        ("owner", query(start="2026-10-02"), token),
        ("owner", query(provider="arxiv"), token),
        ("owner", query(page_size=4), token),
        ("owner", query(), "https://example.org"),
        ("owner", query(), token + "!"),
    ]:
        with pytest.raises(ValueError, match="continuation"):
            await monitor.page(owner, criteria, cursor)
    assert len(calls) == 1
    second = await monitor.page("owner", query(), token)
    assert second.status == "complete" and second.continuation is None
    assert second.results[0].doi == "10.1234/work3"
    assert second.results == (await monitor.page("owner", query(), token)).results
    assert [call["page"] for call in calls] == [1, 2, 2]
    monkeypatch.setattr("cryptography.fernet.time.time", lambda: 3_000_000_000)
    with pytest.raises(ValueError, match="continuation"):
        await monitor.page("owner", query(), token)


async def test_worker_checkpoint_survives_missed_days(
    monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor
) -> None:
    """Only a matching worker with the same key can resume after missing several daily runs."""
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: response(1, 2))
    issued = 1_800_000_000
    monkeypatch.setattr("cryptography.fernet.time.time", lambda: issued)
    preview = (await monitor.page("owner", query())).continuation
    checkpoint = (await monitor.page("owner", query(), durable=True)).continuation
    assert checkpoint and preview

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: pytest.fail("unexpected dispatch"))
    with pytest.raises(ValueError, match="invalid_continuation"):
        await monitor.page("owner", query(), preview, durable=True)
    with pytest.raises(ValueError, match="invalid_continuation"):
        await monitor.page("owner", query(), checkpoint)
    with pytest.raises(ValueError, match="invalid_continuation"):
        await monitor.page("other", query(), checkpoint, durable=True)
    with pytest.raises(ValueError, match="invalid_continuation"):
        await monitor.page("owner", query(text="other"), checkpoint, durable=True)
    rotated = ResearchDiscoveryService().monitoring(Fernet.generate_key())
    with pytest.raises(ValueError, match="invalid_continuation"):
        await rotated.page("owner", query(), checkpoint, durable=True)

    monkeypatch.setattr("cryptography.fernet.time.time", lambda: issued + 86_401)
    with pytest.raises(ValueError, match="invalid_continuation"):
        await monitor.page("owner", query(), preview)
    monkeypatch.setattr("cryptography.fernet.time.time", lambda: issued + 3 * 86_400)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: response(3))
    restarted = ResearchDiscoveryService().monitoring(KEY)
    final = await restarted.page("owner", query(), checkpoint, durable=True)
    assert final.status == "complete" and final.results[0].doi == "10.1234/work3"


async def test_exact_identifiers(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Show provider identities to the user for confirmation."""
    data = response(1, total=1)
    paper = data["results"][0]
    paper["authorships"] = [
        {
            "author": {
                "display_name": "Ada",
                "orcid": "https://orcid.org/0000-0002-1825-0097",
                "id": "https://openalex.org/A1",
            }
        }
    ]
    paper["primary_location"]["source"] = {
        "display_name": "Nature",
        "issn": ["0028-0836"],
        "id": "https://openalex.org/S1",
    }

    def fetch(**kwargs: Any) -> dict[str, Any]:
        filters = kwargs["params"]["filter"]
        assert "authorships.author.orcid:0000-0002-1825-0097" in filters
        assert "primary_location.source.issn:0028-0836" in filters
        return data

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    criteria = query(orcid="https://orcid.org/0000-0002-1825-0097", issn="00280836")
    page = await monitor.page("owner", criteria)
    assert page.identities == {"A1": "Ada", "S1": "Nature"}
    paper["authorships"].append({"author": {**paper["authorships"][0]["author"], "id": "https://openalex.org/A2"}})
    assert (await monitor.page("owner", criteria)).status == "ambiguous_identity"
    paper["authorships"] = []
    assert (await monitor.page("owner", criteria)).status == "unresolved_identity"


async def test_failures_do_not_advance(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Do not report failed, stale or truncated pages as an empty day."""

    def fetch(**kwargs: Any) -> Any:
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    item = response(1, 2, total=4)
    first = await monitor.page("owner", query())
    for outcome, status in [
        (response(1, 2, total=4), "stalled"),
        (response(3, total=4), "incomplete"),
        (response(3, 4, total=5), "incomplete"),
        ({"results": []}, "invalid_response"),
        (TimeoutError("private"), "timeout"),
        (ThirdPartyHTTPStatusError(429, retry_after="30"), "rate_limited"),
    ]:
        item = outcome
        page = await monitor.page("owner", query(), first.continuation)
        assert page.status == status
        assert page.continuation == first.continuation
        if status == "rate_limited":
            assert page.retry_after == "30"
    item = response(total=0)
    assert (await monitor.page("owner", query())).status == "complete"


@pytest.mark.parametrize(
    ("field", "value"), [("title", None), ("publication_date", None), ("publication_date", "2026-10-02bad")]
)
async def test_one_unreadable_record_is_skipped_and_counted(
    monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor, field: str, value: str | None
) -> None:
    """A provider keeps a bad record for years. It must not hold back every later paper."""
    data = response(1, 2, total=3)
    data["results"][0][field] = value
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    first = await monitor.page("owner", query())
    assert first.status == "more" and first.skipped == 1
    assert [r.title for r in first.observations] == ["Work 2"]
    data = response(3, total=3)
    data["results"][0][field] = value
    last = await monitor.page("owner", query(), first.continuation)
    assert last.status == "complete" and last.skipped == 1 and not last.observations
    data = response(1, 2, total=2)
    for work in data["results"]:
        work[field] = value
    # Several records in a row point to a changed provider format, not to one bad record.
    assert (await monitor.page("owner", query())).status == "invalid_response"


async def test_out_of_range_neighbour_is_skipped(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """One misfiled date is skipped, while an ignored date filter still fails the page."""
    data = response(1, 2, total=2)
    data["results"][1]["publication_date"] = "2020-01-01"
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    page = await monitor.page("owner", query())
    assert page.status == "complete" and page.skipped == 1
    data["results"][0]["publication_date"] = "2020-01-01"
    assert (await monitor.page("owner", query())).status == "invalid_response"


async def test_changed_count_restarts_only_a_smaller_slice(
    monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor
) -> None:
    """Halving the interrupted dates guarantees progress however often the count moves."""
    seen = []

    def fetch(**kwargs: Any) -> Any:
        seen.append(kwargs["params"]["filter"])
        return data

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    token = None
    for days in ("2026-10-01,to_publication_date:2026-10-02", "2026-10-01,to_publication_date:2026-10-01"):
        data = response(1, 2, total=4)
        first = await monitor.page("owner", query(), token)
        data = response(3, 4, total=5)
        changed = await monitor.page("owner", query(), first.continuation)
        assert changed.status == "incomplete" and changed.continuation == first.continuation
        token = changed.restart
        data = response(total=0)
        assert (await monitor.page("owner", query(), token)).status == "more"
        assert f"from_publication_date:{days}" in seen[-1]


async def test_overlapping_page_cannot_close_window(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """A partial repeat at the provider page boundary can hide a missing work."""
    data = response(*range(100), total=101)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    criteria = query(page_size=100)
    first = await monitor.page("owner", criteria)
    assert first.status == "more"
    data = response(99, total=101)
    second = await monitor.page("owner", criteria, first.continuation)
    assert second.status == "stalled"
    assert second.continuation == first.continuation
    data = response(100, total=101)
    assert (await monitor.page("owner", criteria, first.continuation)).status == "complete"
    data = response(1, 1, total=2)
    assert (await monitor.page("owner", criteria)).status == "stalled"


async def test_overflow_and_empty_slice(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Narrow an overloaded date interval and report an unsplittable day."""
    data = response(1, 2, total=10001)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    page = await monitor.page("owner", query())
    assert page.status == "more" and not page.results
    assert page.record_count == 0 and not page.observations
    assert (await monitor.page("owner", query(start="2026-10-02", end="2026-10-02"))).status == "overflow"
    data = response(total=0)
    next_page = await monitor.page("owner", query(), page.continuation)
    assert next_page.status == "more"
    assert (await monitor.page("owner", query(), next_page.continuation)).status == "complete"


async def test_arxiv_uses_submission_clock(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Send literal terms through the shared throttle and validate Atom counts."""

    def fetch(**kwargs: Any) -> httpx.Response:
        assert kwargs["request_slot"] is Arxiv._arxiv_request_slot
        params = kwargs["params"]
        assert params["sortBy"] == "submittedDate" and params["start"] == 0
        assert params["search_query"].startswith('all:"water" AND all:"saving" AND cat:')
        assert "cat:cs.AI" in params["search_query"]
        assert "submittedDate:[202610010000 TO 202610032359]" in params["search_query"]
        return httpx.Response(200, content=body)

    monkeypatch.setattr(Arxiv, "fetch", fetch)
    body = b"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
    <opensearch:totalResults>1</opensearch:totalResults><opensearch:startIndex>0</opensearch:startIndex>
    <entry><id>https://arxiv.org/abs/2610.11111v2</id><title>Trial</title>
    <published>2026-10-01T18:23:00Z</published><summary>Study</summary>
    <author><name>Lee</name></author></entry></feed>"""
    criteria = query(provider="arxiv", category="cs.AI")
    page = await monitor.page("owner", criteria)
    assert page.status == "complete"
    assert page.results[0].arxiv_id == "2610.11111"
    assert page.results[0].merged_provenance[0].provider_ids["arxiv_id"] == "2610.11111v2"
    assert page.results[0].abstract == "Study"
    assert page.observations[0].provider_ids["arxiv_id"] == "2610.11111v2"
    body = body.replace(b"2610.11111v2", b"2610.11111")
    assert (await monitor.page("owner", criteria)).status == "invalid_response"
    body = b"<feed/>"
    assert (await monitor.page("owner", criteria)).status == "invalid_response"


async def test_monitor_obeys_router_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider denial stops before dispatch."""
    from tldw_Server_API.app.core.Research.discovery.adapters import default_discovery_adapters
    from tldw_Server_API.app.core.Research.discovery.catalog import default_source_catalog
    from tldw_Server_API.app.core.Research.discovery.router import ResearchSourceRouter

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: pytest.fail("unexpected dispatch"))
    router = ResearchSourceRouter(
        catalog=default_source_catalog(), adapters=default_discovery_adapters(), rate_limiter=lambda provider: False
    )
    reader = ResearchDiscoveryService(router=router).monitoring(KEY)
    assert (await reader.page("owner", query())).status == "rate_limited"


async def test_late_indexing_and_repeat_order(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """A later overlapping query sees a previously missing work with stable DOI identity."""
    data = response(1, total=1)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    first = await monitor.page("owner", query())
    data = response(2, 1, total=2)
    later = await monitor.page("owner", query(start="2026-10-02", end="2026-10-05"))
    data = response(1, 2, total=2)
    replay = await monitor.page("owner", query(start="2026-10-02", end="2026-10-05"))
    assert later.results == replay.results
    assert {r.fingerprint for r in later.results} - {r.fingerprint for r in first.results} == {"doi:10.1234/work2"}


async def test_shared_doi_survives_provider_replay(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """A2 discovery inputs converge even if an interrupted reader replays the last page."""
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: response(kwargs["params"]["page"], total=2))
    entries = "".join(
        f"""<entry><id>https://arxiv.org/abs/2610.1111{i}v1</id><title>Paper {i}</title>
        <published>2026-10-01T18:23:00Z</published><arxiv:doi>10.1234/Work{i}</arxiv:doi></entry>"""
        for i in (2, 3)
    )
    body = f"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
        xmlns:arxiv="http://arxiv.org/schemas/atom"><opensearch:totalResults>2</opensearch:totalResults>
        <opensearch:startIndex>0</opensearch:startIndex>{entries}</feed>"""

    def fetch(**kwargs: Any) -> httpx.Response:
        return httpx.Response(200, text=body)

    monkeypatch.setattr(Arxiv, "fetch", fetch)
    criteria = query(page_size=1)
    first = await monitor.page("owner", criteria)
    last = await monitor.page("owner", criteria, first.continuation)
    replayed = await monitor.page("owner", criteria, first.continuation)
    arxiv = await monitor.page("owner", query(provider="arxiv"))
    assert last.status == arxiv.status == "complete"
    ordered = first.results + last.results + arxiv.results
    reversed_replay = arxiv.results + replayed.results + first.results
    assert len(ordered) == 4
    assert sorted(r.fingerprint for r in ordered) == sorted(r.fingerprint for r in reversed_replay)
    assert {r.fingerprint for r in ordered} == {"doi:10.1234/work1", "doi:10.1234/work2", "doi:10.1234/work3"}


async def test_out_of_window_and_missing_ids(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Ignored date filters and works without a stable provider ID must not advance progress."""
    data = response(1, total=1)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    assert (await monitor.page("owner", query(end="2026-10-01"))).status == "invalid_response"
    data = response(1, total=1)
    del data["results"][0]["id"]
    assert (await monitor.page("owner", query())).status == "invalid_response"


def test_capabilities_describe_supported_criteria() -> None:
    """Preview clients can distinguish provider clocks and selectable filters."""
    assert query().capabilities.date_field == "publication_date"
    assert query().capabilities.filters == ("orcid", "issn")
    assert query(provider="arxiv").capabilities.date_field == "submittedDate"
    assert query(provider="arxiv").capabilities.filters == ("category",)


@pytest.mark.parametrize(
    "bad_filter",
    [
        {"orcid": "00000000--0000-0002-1825-0097"},
        {"issn": "0028--0836"},
        {"orcid": "0000--0002-1825-0097"},
        {"start": 0, "end": 0},
    ],
)
def test_malformed_scope(bad_filter: dict[str, Any]) -> None:
    """Reject malformed separators and epoch coercion in a calendar window."""
    with pytest.raises(ValidationError):
        query(**bad_filter)


async def test_confirmed_empty_day(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Only a previously approved author and venue can close a filtered empty day."""
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: response(total=0))
    criteria = query(orcid="0000-0002-1825-0097", issn="0028-0836")
    assert (await monitor.page("owner", criteria)).status == "unresolved_identity"
    empty = await monitor.page("owner", criteria, confirmed_ids=("S1", "A1"))
    assert empty.status == "complete"
    assert not empty.observations and empty.record_count == 0


@pytest.mark.parametrize("invalid", [("S1",), ("A1", "A2"), ("A1", "A1"), ("A1", "S"), ("A1", "S1?"), (1, "S1"), None])
async def test_invalid_confirmations_fail_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor, invalid: Any
) -> None:
    """Do not accept missing, repeated, malformed or wrong-kind provider IDs."""
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: pytest.fail("unexpected dispatch"))
    with pytest.raises(ValueError, match="invalid_confirmed_ids"):
        await monitor.page("owner", query(orcid="0000-0002-1825-0097", issn="0028-0836"), confirmed_ids=invalid)


async def test_pinned_identities_on_resume(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Changing the confirmation invalidates the token and provider identity drift stops the read."""
    criteria = query(issn="0028-0836", page_size=1)
    source = {"id": "S1", "display_name": "Nature", "issn": ["0028-0836"]}

    def fetch(**kwargs: Any) -> dict[str, Any]:
        data = response(kwargs["params"]["page"], total=2)
        data["results"][0]["primary_location"]["source"] = source
        return data

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    first = await monitor.page("owner", criteria, confirmed_ids=("S1",))
    assert first.status == "more" and first.record_count == 1
    assert first.observations[0].provider_ids["openalex_id"] == "https://openalex.org/W1"
    for changed in [("S2",), ()]:
        with pytest.raises(ValueError, match="invalid_continuation"):
            await monitor.page("owner", criteria, first.continuation, confirmed_ids=changed)
    source["id"] = "S2"
    for token in [None, first.continuation]:
        drift = await monitor.page("owner", criteria, token, confirmed_ids=("S1",))
        assert drift.status == "ambiguous_identity" and drift.continuation == token
        assert not drift.results and not drift.observations and drift.record_count == 0


async def test_distinct_observations_behind_merged_work(
    monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor
) -> None:
    """A shared DOI must preserve both source records and their own evidence."""
    data = response(2, 1, total=2)
    data["results"][0]["doi"] = "https://doi.org/10.1234/Work1"
    data["results"][1]["primary_location"]["license"] = None
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    page = await monitor.page("owner", query())
    assert page.status == "complete" and len(page.results) == 1
    assert page.record_count == 2
    assert [(r.provider_ids["openalex_id"], r.title, r.abstract) for r in page.observations] == [
        ("https://openalex.org/W2", "Work 2", "water"),
        ("https://openalex.org/W1", "Work 1", None),
    ]


async def test_unparseable_provider_link_is_counted(monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor) -> None:
    """Malformed provider metadata must neither crash nor hold the window forever."""
    data = response(1, 2)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **kwargs: data)
    first = await monitor.page("owner", query())
    data = response(3)
    del data["results"][0]["doi"]
    data["results"][0]["primary_location"]["landing_page_url"] = "https://[broken"
    page = await monitor.page("owner", query(), first.continuation)
    assert page.status == "complete" and page.skipped == 1 and not page.observations


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("effect of irrigation", 'all:"effect" AND all:"irrigation"'),
        ("rice - (AWD)", 'all:"rice" AND all:"(AWD)"'),
        ("maize OR all", 'all:"maize" AND all:"all"'),
        ("to be", 'all:"to be"'),
    ],
)
async def test_arxiv_finds_every_word_in_any_order(
    monkeypatch: pytest.MonkeyPatch, monitor: DiscoveryMonitor, text: str, expected: str
) -> None:
    """Match papers as OpenAlex does. A literal phrase would report a false quiet day."""
    seen: list[str] = []

    def fetch(expression: str, offset: int, size: int) -> tuple[list[Any], int]:
        seen.append(expression)
        return [], 0

    monkeypatch.setattr(Arxiv, "fetch_monitoring_entries", fetch)
    await monitor.page("owner", query(provider="arxiv", text=text))
    assert seen[0].split(" AND submittedDate")[0] == expected
