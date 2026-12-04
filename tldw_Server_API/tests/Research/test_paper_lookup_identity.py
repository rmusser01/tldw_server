"""Verify exact DOI identity through the paper lookup routes."""

import httpx
import pytest

from tldw_Server_API.app.core.Third_Party import OSF, EarthRxiv, Zenodo


@pytest.mark.parametrize("provider", ["osf", "earthrxiv", "zenodo"])
@pytest.mark.parametrize("matches", [True, False])
@pytest.mark.asyncio
async def test_by_doi_requires_one_of_the_records_own_identifiers(provider, matches, monkeypatch, paper_search_app):
    doi = "10.1234/target"
    unrelated = {"id": "wrong", "attributes": {"title": "Other", "description": doi, "doi": "10.1234/other"}}
    calls = []

    def fetch_records(**kwargs):
        params = kwargs["params"]
        calls.append(params)
        if provider == "zenodo":
            records = [{"id": "wrong", "metadata": {"title": "Other", "description": doi}}]
            if matches:
                records.append(
                    {"id": "right", "doi": "10.1234/version", "conceptdoi": doi.upper(), "metadata": {"title": "Right"}}
                )
            return {"hits": {"hits": records}}
        records = [unrelated]
        if "q" in params and matches:
            field = "article_doi" if provider == "earthrxiv" else "preprint_doi"
            records.append({"id": "right", "attributes": {"title": "Right", field: doi.upper()}})
        return {"data": records}

    def fetch(**kwargs):
        return httpx.Response(200, json=fetch_records(**kwargs))

    adapter = {"osf": OSF, "earthrxiv": EarthRxiv, "zenodo": Zenodo}[provider]
    monkeypatch.setattr(adapter, "fetch", fetch)
    monkeypatch.setattr(adapter, "fetch_json_checked" if provider == "zenodo" else "fetch_json", fetch_records)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        reply = await client.get(
            f"/api/v1/paper-search/{provider}/by-doi", params={"doi": "https://doi.org/10.1234/TARGET"}
        )

    assert 1 <= len(calls) <= {"osf": 3, "earthrxiv": 2, "zenodo": 1}[provider]
    assert reply.status_code == (200 if matches else 404)
    if matches:
        assert reply.json()["id"] == "right"
        assert reply.json()["doi"] is not None


@pytest.mark.parametrize("provider", ["osf", "earthrxiv"])
def test_osf_family_uses_bare_doi_for_the_first_exact_request(provider, monkeypatch):
    adapter = OSF if provider == "osf" else EarthRxiv
    lookup = OSF.get_preprint_by_doi if provider == "osf" else EarthRxiv.get_item_by_doi
    requests = []
    response = httpx.Response(200, json={"data": [{"id": "known", "attributes": {"doi": "doi:10.1234/Works"}}]})

    def fetch(**kwargs):
        requests.append(kwargs["params"])
        return response

    monkeypatch.setattr(adapter, "fetch", fetch)
    item, err = lookup("https://dx.doi.org/10.1234/WORKS")
    params = {"filter[doi]": "10.1234/works", "page[size]": 1}
    if provider == "earthrxiv":
        params["filter[provider]"] = "eartharxiv"
    assert requests == [params]
    assert item["id"] == "known" and err is None


@pytest.mark.parametrize(
    "identity",
    [
        {"metadata": {"doi": "10.1234/work"}},
        {"doi": "10.1234/work"},
        {"conceptdoi": "10.1234/work"},
        {"pids": {"doi": {"identifier": "10.1234/work"}}},
        {"parent": {"pids": {"doi": {"identifier": "10.1234/work"}}}},
    ],
)
def test_zenodo_identifies_version_and_concept_dois(identity, monkeypatch):
    raw = {"id": 41, **identity}
    monkeypatch.setattr(Zenodo, "fetch_json_checked", lambda **kwargs: [raw])
    item, err = Zenodo.get_record_by_doi("doi:10.1234/WORK")
    assert err is None and (item["id"], item["doi"]) == ("41", "10.1234/work")


def test_rejected_osf_filters_and_unrelated_fallback_are_a_miss(monkeypatch):
    calls = []

    def fetch(**kwargs):
        params = kwargs["params"]
        calls.append(params)
        if "q" not in params:
            return httpx.Response(400)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "other",
                        "attributes": {
                            "description": "cites 10.1234/needle",
                            "doi": "10.1234/other",
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(OSF, "fetch", fetch)
    assert OSF.get_preprint_by_doi("10.1234/needle") == (None, None)
    assert len(calls) == 3


@pytest.mark.parametrize("provider", ["osf", "earthrxiv"])
@pytest.mark.parametrize(
    "attributes,links,target,primary",
    [
        (
            {"doi": None},
            {"preprint_doi": "https://doi.org/10.31235/OSF.IO/ABC_V1", "doi": None},
            "10.31235/osf.io/abc_v1",
            "10.31235/osf.io/abc_v1",
        ),
        ({"doi": None}, {"doi": "https://doi.org/10.1234/ARTICLE"}, "10.1234/article", "10.1234/article"),
        (
            {"doi": None},
            {"preprint_doi": "https://doi.org/10.31235/OSF.IO/ABC_V1", "doi": "https://doi.org/10.1234/ARTICLE"},
            "10.1234/article",
            "10.31235/osf.io/abc_v1",
        ),
        (
            {"doi": "10.1234/Original"},
            {"preprint_doi": "https://doi.org/10.31235/OSF.IO/ABC_V1"},
            "10.31235/osf.io/abc_v1",
            "10.1234/Original",
        ),
    ],
    ids=["minted-preprint", "article", "primary-preprint", "existing-attribute"],
)
@pytest.mark.asyncio
async def test_osf_family_matches_named_doi_links(
    provider, attributes, links, target, primary, monkeypatch, paper_search_app
):
    adapter = OSF if provider == "osf" else EarthRxiv
    incidental = {"id": "wrong", "attributes": {"title": "Reference"}, "links": {"html": f"https://doi.org/{target}"}}
    matching = {"id": "right", "attributes": {"title": "Preprint", **attributes}, "links": links}

    def fetch(**kwargs):
        records = [incidental, matching] if "q" in kwargs["params"] else [incidental]
        return httpx.Response(200, json={"data": records})

    monkeypatch.setattr(adapter, "fetch", fetch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        reply = await client.get(f"/api/v1/paper-search/{provider}/by-doi", params={"doi": target})

    assert reply.status_code == 200
    assert (reply.json()["id"], reply.json()["doi"]) == ("right", primary)


@pytest.mark.parametrize("provider", ["osf", "earthrxiv"])
def test_osf_family_search_preserves_primary_doi_and_records_without_dois(provider, monkeypatch):
    adapter = OSF if provider == "osf" else EarthRxiv
    search = OSF.search_preprints if provider == "osf" else EarthRxiv.search_items
    records = [
        {
            "id": "legacy",
            "attributes": {"doi": "10.1234/Original"},
            "links": {"preprint_doi": "https://doi.org/10.1234/alias"},
        },
        {"id": "linked", "links": {"preprint_doi": "https://doi.org/10.1234/Linked"}},
        {"id": "other", "attributes": {}, "links": {"html": "https://doi.org/10.1234/cited", "doi": None}},
    ]
    monkeypatch.setattr(adapter, "fetch_json", lambda **kwargs: {"data": records})
    items, total, error = search("paper", page=1, results_per_page=10)
    assert (total, error) == (3, None)
    assert [(item["id"], item["doi"]) for item in items] == [
        ("legacy", "10.1234/Original"),
        ("linked", "10.1234/linked"),
        ("other", None),
    ]


@pytest.mark.parametrize("provider", ["osf", "earthrxiv"])
@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.asyncio
async def test_osf_family_filter_http_errors_fail_fast_without_fallback(
    provider, status, monkeypatch, paper_search_app
):
    adapter = OSF if provider == "osf" else EarthRxiv
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs["params"])
        return httpx.Response(status)

    monkeypatch.setattr(adapter, "fetch", fetch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        reply = await client.get(f"/api/v1/paper-search/{provider}/by-doi", params={"doi": "10.1234/target"})

    expected = {"filter[doi]": "10.1234/target", "page[size]": 1}
    if provider == "earthrxiv":
        expected["filter[provider]"] = "eartharxiv"
    assert calls == [expected]
    assert reply.status_code == status
