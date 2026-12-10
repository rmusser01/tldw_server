import json

import pytest
from httpx import ASGITransport, AsyncClient, Client, MockTransport, Response
from loguru import logger

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Third_Party import Crossref, Figshare, OpenAlex, Zenodo


@pytest.mark.asyncio
async def test_paper_search_arxiv_success(monkeypatch, paper_search_app):
    def _fake_arxiv(query, author, year, start_index, page_size):
        items = [
            {
                "id": "1234.5678v1",
                "title": "Attention Is All You Need",
                "authors": "Vaswani, A.; Shazeer, N.; et al.",
                "published_date": "2017-06-01",
                "abstract": "We propose the Transformer...",
                "pdf_url": "http://arxiv.org/pdf/1234.5678.pdf",
            },
            {
                "id": "2345.6789v1",
                "title": "Transformers in Vision",
                "authors": "Dosovitskiy, A.; et al.",
                "published_date": "2020-10-01",
                "abstract": "We explore ViT...",
                "pdf_url": "http://arxiv.org/pdf/2345.6789.pdf",
            },
        ]
        return items, 2, None

    from tldw_Server_API.app.core.Third_Party import Arxiv as _Arxiv
    monkeypatch.setattr(_Arxiv, "search_arxiv_custom_api", _fake_arxiv)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/arxiv",
            params={"query": "transformer", "page": 1, "results_per_page": 2},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 2
        assert data["page"] == 1
        assert data["results_per_page"] == 2
        assert data["total_pages"] == 1
        assert len(data["items"]) == 2
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 2,
            "total": 2,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_paper_search_biorxiv_success(monkeypatch, paper_search_app):

    def _fake_bio(q, server, f, t, category, offset, limit, recent_days=None, recent_count=None, lookahead=False):

        items = [
            {
                "doi": "10.1101/2020.01.01.123456",
                "title": "Sample BioRxiv Paper",
                "authors": "Doe, J.; Roe, R.",
                "category": "bioinformatics",
                "date": "2020-01-01",
                "abstract": "This is a test abstract.",
                "server": server,
                "version": 1,
                "url": "https://www.biorxiv.org/content/10.1101/2020.01.01.123456v1",
                "pdf_url": "https://www.biorxiv.org/content/10.1101/2020.01.01.123456v1.full.pdf",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "search_biorxiv", _fake_bio)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv",
            params={"q": "genomics", "server": "biorxiv", "page": 1, "results_per_page": 1},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert data["page"] == 1
        assert data["results_per_page"] == 1
        assert data["total_pages"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 1,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_paper_search_semantic_scholar_success(monkeypatch, paper_search_app):

    def _fake_s2(query, offset, limit, fos, pub_types, year_range, venue, min_citations, open_access_only, fields_to_return=None):

        return (
            {
                "total": 1,
                "offset": 0,
                "next": None,
                "data": [
                    {
                        "paperId": "paper-1",
                        "title": "Graph Neural Networks",
                        "authors": [{"authorId": "1", "name": "A. Researcher"}],
                    }
                ],
            },
            None,
        )

    from tldw_Server_API.app.core.Third_Party import Semantic_Scholar as _S2
    monkeypatch.setattr(_S2, "search_papers_semantic_scholar", _fake_s2)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/semantic-scholar",
            params={"query": "graph neural networks", "page": 1, "results_per_page": 2},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert data["page"] == 1
        assert data["limit"] == 2
        assert data["offset"] == 0
        assert data["total_pages"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 2,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_paper_search_semantic_scholar_error_mapping(monkeypatch, paper_search_app):

    def _fake_s2(query, offset, limit, fos, pub_types, year_range, venue, min_citations, open_access_only, fields_to_return=None):

        return None, "Semantic Scholar API HTTP Error: 429 - Too Many Requests."

    from tldw_Server_API.app.core.Third_Party import Semantic_Scholar as _S2
    monkeypatch.setattr(_S2, "search_papers_semantic_scholar", _fake_s2)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/semantic-scholar",
            params={"query": "graph neural networks", "page": 1, "results_per_page": 2},
        )
        # Expect 502 mapped from HTTP error
        assert r.status_code in (429, 502)


@pytest.mark.asyncio
async def test_paper_search_pubmed_success(monkeypatch, paper_search_app):

    def _fake_pubmed(q, offset, limit, from_year, to_year, free_full_text):

        items = [
            {
                "pmid": "12345678",
                "title": "Sample PubMed Article",
                "authors": "Doe J, Roe R",
                "journal": "Sample Journal",
                "pub_date": "2021 Jan 01",
                "doi": "10.1000/example.doi",
                "url": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
                "pmcid": "7654321",
                "pmc_url": "https://pmc.ncbi.nlm.nih.gov/7654321/",
                "pdf_url": "https://pmc.ncbi.nlm.nih.gov/7654321/pdf",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import PubMed as _Pub
    monkeypatch.setattr(_Pub, "search_pubmed", _fake_pubmed)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/pubmed",
            params={"q": "cancer immunotherapy", "page": 1, "results_per_page": 1, "free_full_text": True},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert data["page"] == 1
        assert data["results_per_page"] == 1
        assert data["total_pages"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 1,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_paper_search_pubmed_error_mapping(monkeypatch, paper_search_app):

    def _fake_pubmed_err(q, offset, limit, from_year, to_year, free_full_text):

        return None, 0, "PubMed API HTTP Error: 429"

    from tldw_Server_API.app.core.Third_Party import PubMed as _Pub
    monkeypatch.setattr(_Pub, "search_pubmed", _fake_pubmed_err)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/pubmed",
            params={"q": "cancer", "page": 1, "results_per_page": 1},
        )
    assert r.status_code in (429, 502)


@pytest.mark.asyncio
async def test_figshare_search_success(monkeypatch, paper_search_app):

    def _fake_figshare(q, page, results_per_page, order, order_direction, search_for):

        items = [
            {
                "id": "42",
                "title": "Figshare Dataset",
                "authors": "Doe, J.",
                "pub_date": "2024-01-01",
                "doi": "10.6084/m9.figshare.42",
                "url": "https://figshare.com/articles/dataset/42",
                "provider": "figshare",
            }
        ]
        return items, 21, None

    from tldw_Server_API.app.core.Third_Party import Figshare as _Figshare
    monkeypatch.setattr(_Figshare, "search_articles", _fake_figshare)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/figshare",
            params={"q": "dataset", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 21
        assert data["page"] == 1
        assert data["results_per_page"] == 10
        assert data["total_pages"] == 3
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 21,
            "total_pages": 3,
            "has_more": True,
        }


@pytest.mark.asyncio
async def test_hal_search_success(monkeypatch, paper_search_app):

    def _fake_hal(q, start, rows, fl, fqs, sort, scope):

        items = [
            {
                "id": "hal-01234567",
                "title": "HAL Research Record",
                "authors": "Roe, R.",
                "pub_date": "2023-05-01",
                "doi": "10.1000/hal-record",
                "url": "https://hal.science/hal-01234567",
                "provider": "hal",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import HAL as _HAL
    monkeypatch.setattr(_HAL, "search", _fake_hal)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/hal",
            params={"q": "title_t:japon", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_ieee_search_success(monkeypatch, paper_search_app):

    def _fake_ieee(q, offset, results_per_page, from_year, to_year, publication_title, authors):

        items = [
            {
                "id": "ieee-123",
                "title": "IEEE Conference Paper",
                "authors": "Smith, A.",
                "pub_date": "2022-06-01",
                "doi": "10.1109/TEST.2022.123",
                "url": "https://ieeexplore.ieee.org/document/123",
                "provider": "ieee",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import IEEE_Xplore as _IEEE
    monkeypatch.setattr(_IEEE, "search_ieee", _fake_ieee)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/ieee",
            params={"q": "transformer", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_springer_search_success(monkeypatch, paper_search_app):

    def _fake_springer(q, offset, results_per_page, venue, from_year, to_year):

        items = [
            {
                "id": "springer-456",
                "title": "Springer Journal Article",
                "authors": "Taylor, B.",
                "pub_date": "2021-03-15",
                "doi": "10.1007/s00134-021-456",
                "url": "https://link.springer.com/article/10.1007/s00134-021-456",
                "provider": "springer",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import Springer_Nature as _Springer
    monkeypatch.setattr(_Springer, "search_springer", _fake_springer)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/springer",
            params={"q": "critical care", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_acm_search_success(monkeypatch, paper_search_app):

    def _fake_openalex(q, offset, results_per_page, venue, from_year, to_year):

        items = [
            {
                "id": "acm-789",
                "title": "ACM Proceedings Paper",
                "authors": "Nguyen, C.",
                "pub_date": "2020-09-20",
                "doi": "10.1145/1234567.8901234",
                "url": "https://dl.acm.org/doi/10.1145/1234567.8901234",
                "provider": "acm",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import OpenAlex as _OpenAlex
    monkeypatch.setattr(_OpenAlex, "search_openalex", _fake_openalex)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/acm",
            params={"q": "distributed systems", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_wiley_search_success(monkeypatch, paper_search_app):

    def _fake_openalex(q, offset, results_per_page, venue, from_year, to_year):

        items = [
            {
                "id": "wiley-012",
                "title": "Wiley Review Article",
                "authors": "Patel, D.",
                "pub_date": "2019-11-11",
                "doi": "10.1002/wiley.012",
                "url": "https://onlinelibrary.wiley.com/doi/10.1002/wiley.012",
                "provider": "wiley",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import OpenAlex as _OpenAlex
    monkeypatch.setattr(_OpenAlex, "search_openalex", _fake_openalex)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/wiley",
            params={"q": "cardiology", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_scopus_search_success(monkeypatch, paper_search_app):

    def _fake_scopus(q, offset, results_per_page, from_year, to_year, open_access_only):

        items = [
            {
                "id": "scopus-345",
                "title": "Scopus Indexed Article",
                "authors": "Kim, E.",
                "pub_date": "2018-07-07",
                "doi": "10.1016/j.test.2018.07.007",
                "url": "https://www.scopus.com/record/display.uri?eid=2-s2.0-345",
                "provider": "scopus",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import Elsevier_Scopus as _Scopus
    monkeypatch.setattr(_Scopus, "search_scopus", _fake_scopus)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/scopus",
            params={"q": "graph learning", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_chemrxiv_items_search_success(monkeypatch, paper_search_app):

    def _fake_chemrxiv(term, skip, limit, sort, author, searchDateFrom, searchDateTo, searchLicense, categoryIds_list, subjectIds_list):

        items = [
            {
                "id": "chemrxiv-678",
                "title": "ChemRxiv Preprint",
                "authors": "Lopez, F.",
                "pub_date": "2024-02-14",
                "doi": "10.26434/chemrxiv-678",
                "url": "https://chemrxiv.org/engage/chemrxiv/article-details/678",
                "provider": "chemrxiv",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import ChemRxiv as _ChemRxiv
    monkeypatch.setattr(_ChemRxiv, "search_items", _fake_chemrxiv)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/chemrxiv/items",
            params={"term": "catalysis", "skip": 0, "limit": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_earthrxiv_search_success(monkeypatch, paper_search_app):

    def _fake_earthrxiv(term, page, results_per_page, from_date):

        items = [
            {
                "id": "earthrxiv-901",
                "title": "EarthArXiv Preprint",
                "authors": "Garcia, H.",
                "pub_date": "2023-08-18",
                "doi": "10.31223/earthrxiv.901",
                "url": "https://eartharxiv.org/repository/view/901/",
                "provider": "earthrxiv",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import EarthRxiv as _EarthRxiv
    monkeypatch.setattr(_EarthRxiv, "search_items", _fake_earthrxiv)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/earthrxiv",
            params={"term": "climate", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_osf_search_success(monkeypatch, paper_search_app):

    def _fake_osf(term, page, results_per_page, provider, from_date):

        items = [
            {
                "id": "osf-234",
                "title": "OSF Preprint",
                "authors": "Ivanov, I.",
                "pub_date": "2022-04-22",
                "doi": "10.31219/osf.io/234ab",
                "url": "https://osf.io/preprints/osf/234ab",
                "provider": "osf",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import OSF as _OSF
    monkeypatch.setattr(_OSF, "search_preprints", _fake_osf)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/osf",
            params={"term": "reproducibility", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_zenodo_search_success(monkeypatch, paper_search_app):

    def _fake_zenodo(q, page, results_per_page, type, subtype, communities):

        items = [
            {
                "id": "zenodo-567",
                "title": "Zenodo Record",
                "authors": "Brown, J.",
                "pub_date": "2021-12-12",
                "doi": "10.5281/zenodo.567",
                "url": "https://zenodo.org/records/567",
                "provider": "zenodo",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import Zenodo as _Zenodo
    monkeypatch.setattr(_Zenodo, "search_records", _fake_zenodo)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/zenodo",
            params={"q": "llm", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_vixra_search_success(monkeypatch, paper_search_app):

    def _fake_vixra(term, page, results_per_page):

        items = [
            {
                "id": "vixra-890",
                "title": "viXra Submission",
                "authors": "Singh, K.",
                "pub_date": "2020-10-10",
                "url": "https://vixra.org/abs/2010.0890",
                "provider": "vixra",
            }
        ]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import Vixra as _Vixra
    monkeypatch.setattr(_Vixra, "search", _fake_vixra)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/vixra/search",
            params={"term": "quantum", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_biorxiv_by_doi_success(monkeypatch, paper_search_app):

    def _fake_by_doi(doi, server):

        return {
            "doi": doi,
            "title": "A test preprint",
            "authors": "A. Author; B. Author",
            "category": "bioinformatics",
            "date": "2024-09-01",
            "abstract": "Test abstract",
            "server": server,
            "version": 1,
            "url": f"https://www.{server}.org/content/{doi}v1",
            "pdf_url": f"https://www.{server}.org/content/{doi}v1.full.pdf",
        }, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "get_biorxiv_by_doi", _fake_by_doi)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv/by-doi",
            params={"doi": "10.1101/2021.11.09.467936", "server": "biorxiv"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["doi"].startswith("10.1101/")


@pytest.mark.asyncio
async def test_biorxiv_by_doi_not_found(monkeypatch, paper_search_app):

    def _fake_by_doi_notfound(doi, server):

        return None, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "get_biorxiv_by_doi", _fake_by_doi_notfound)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv/by-doi",
            params={"doi": "10.1101/does.not.exist", "server": "biorxiv"},
        )
        assert r.status_code == 404


@pytest.mark.asyncio
async def test_arxiv_by_id_success(monkeypatch, paper_search_app):
    def _fake_arxiv_by_id(paper_id):

        return {
            "id": paper_id,
            "title": "Attention Is All You Need",
            "authors": "Vaswani, A.; Shazeer, N.; et al.",
            "published_date": "2017-06-01",
            "abstract": "We propose the Transformer...",
            "pdf_url": "http://arxiv.org/pdf/1706.03762.pdf",
        }, None

    from tldw_Server_API.app.core.Third_Party import Arxiv as _Arxiv
    monkeypatch.setattr(_Arxiv, "get_arxiv_by_id", _fake_arxiv_by_id)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/arxiv/by-id",
            params={"id": "1706.03762"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["id"] == "1706.03762"


@pytest.mark.asyncio
async def test_arxiv_by_id_not_found(monkeypatch, paper_search_app):
    def _fake_arxiv_by_id_notfound(paper_id):

        return None, None

    from tldw_Server_API.app.core.Third_Party import Arxiv as _Arxiv
    monkeypatch.setattr(_Arxiv, "get_arxiv_by_id", _fake_arxiv_by_id_notfound)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/arxiv/by-id",
            params={"id": "0000.00000"},
        )
        assert r.status_code == 404


@pytest.mark.asyncio
async def test_semantic_scholar_by_id_success(monkeypatch, paper_search_app):
    def _fake_s2_details(paper_id, fields_to_return='paperId,title,abstract,year,citationCount,authors,venue,openAccessPdf,url,publicationTypes,publicationDate,externalIds'):

        return {
            "paperId": paper_id,
            "title": "Graph Neural Networks",
            "abstract": "An overview of GNNs...",
            "year": 2020,
            "citationCount": 1234,
            "authors": [{"name": "A. Author"}],
            "venue": "NeurIPS",
            "openAccessPdf": {"url": "https://example/pdf", "status": "GREEN"},
            "url": "https://www.semanticscholar.org/paper/abcdef",
            "publicationTypes": ["JournalArticle"],
            "publicationDate": "2020-12-01",
            "externalIds": {"DOI": "10.1000/xyz"}
        }, None

    from tldw_Server_API.app.core.Third_Party import Semantic_Scholar as _S2
    monkeypatch.setattr(_S2, "get_paper_details_semantic_scholar", _fake_s2_details)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/semantic-scholar/by-id",
            params={"paper_id": "abcdef"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["paperId"] == "abcdef"


@pytest.mark.asyncio
async def test_semantic_scholar_by_id_not_found(monkeypatch, paper_search_app):
    def _fake_s2_notfound(paper_id, fields_to_return='paperId,title,abstract,year,citationCount,authors,venue,openAccessPdf,url,publicationTypes,publicationDate,externalIds'):

        return None, "Semantic Scholar API HTTP Error: 404 - Not Found"

    from tldw_Server_API.app.core.Third_Party import Semantic_Scholar as _S2
    monkeypatch.setattr(_S2, "get_paper_details_semantic_scholar", _fake_s2_notfound)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/semantic-scholar/by-id",
            params={"paper_id": "notfound"},
        )
        assert r.status_code in (404, 502)


@pytest.mark.asyncio
async def test_pubmed_by_id_success(monkeypatch, paper_search_app):
    def _fake_pubmed_by_id(pmid):

        return {
            "pmid": pmid,
            "title": "A Sample PubMed Record",
            "authors": "Doe J, Roe R",
            "journal": "Journal of Testing",
            "pub_date": "2022 Jan 01",
            "abstract": "This is a test abstract from PubMed.",
            "doi": "10.1000/test",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "pmcid": None,
            "pmc_url": None,
            "pdf_url": None,
        }, None

    from tldw_Server_API.app.core.Third_Party import PubMed as _Pub
    monkeypatch.setattr(_Pub, "get_pubmed_by_id", _fake_pubmed_by_id)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/pubmed/by-id",
            params={"pmid": "12345678"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["pmid"] == "12345678"
        assert data.get("abstract") is not None


@pytest.mark.asyncio
async def test_pubmed_by_id_not_found(monkeypatch, paper_search_app):
    def _fake_pubmed_by_id_notfound(pmid):

        return None, None

    from tldw_Server_API.app.core.Third_Party import PubMed as _Pub
    monkeypatch.setattr(_Pub, "get_pubmed_by_id", _fake_pubmed_by_id_notfound)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/pubmed/by-id",
            params={"pmid": "99999999"},
        )
        assert r.status_code == 404


@pytest.mark.asyncio
async def test_biorxiv_pubs_search_success(monkeypatch, paper_search_app):
    def _fake_pubs(server, f, t, offset, limit, recent_days, recent_count, q, lookahead=False):

        items = [{
            "biorxiv_doi": "10.1101/2021.11.09.467936",
            "published_doi": "10.7554/eLife.75393",
            "published_journal": "eLife",
            "preprint_platform": server,
            "preprint_title": "A test preprint",
            "preprint_authors": "Doe, J.; Roe, R.",
            "preprint_category": "cell biology",
            "preprint_date": "2024-09-01",
            "published_date": "2024-11-01",
            "preprint_abstract": "Test",
            "preprint_author_corresponding": "Doe",
            "preprint_author_corresponding_institution": "Uni"
        }]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "search_biorxiv_pubs", _fake_pubs)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv-pubs",
            params={"server": "biorxiv", "recent_days": 7, "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }
        # Now request compact (no abstracts)
        r2 = await client.get(
            "/api/v1/paper-search/biorxiv-pubs",
            params={"server": "biorxiv", "recent_days": 7, "page": 1, "results_per_page": 10, "include_abstracts": False},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }
        assert d2["items"][0].get("preprint_abstract") is None


@pytest.mark.asyncio
async def test_biorxiv_pubs_by_doi_success(monkeypatch, paper_search_app):
    def _fake_pub_by_doi(doi, server):

        return {
            "biorxiv_doi": doi,
            "published_doi": "10.7554/eLife.75393",
            "published_journal": "eLife",
            "preprint_platform": server,
        }, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "get_biorxiv_published_by_doi", _fake_pub_by_doi)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv-pubs/by-doi",
            params={"doi": "10.1101/2021.11.09.467936", "server": "biorxiv"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["published_doi"] is not None
        # Compact include_abstracts=false
        r2 = await client.get(
            "/api/v1/paper-search/biorxiv-pubs/by-doi",
            params={"doi": "10.1101/2021.11.09.467936", "server": "biorxiv", "include_abstracts": False},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2.get("preprint_abstract") is None


@pytest.mark.asyncio
async def test_biorxiv_funder_search_success(monkeypatch, paper_search_app):
    def _fake_funder(server, ror_id, from_date, to_date, offset, limit, recent_days, recent_count, category, lookahead=False):

        items = [{
            "doi": "10.1101/2024.01.01.123456",
            "title": "Funded Preprint",
            "authors": "Doe, J.; Roe, R.",
            "category": "bioinformatics",
            "date": "2024-01-01",
            "abstract": "Test abstract",
            "server": server,
            "version": 1,
            "url": "https://www.biorxiv.org/content/10.1101/2024.01.01.123456v1",
            "pdf_url": "https://www.biorxiv.org/content/10.1101/2024.01.01.123456v1.full.pdf",
            "funder": {"name": "Test Funder", "id": ror_id},
        }]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "search_biorxiv_funder", _fake_funder)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv/funder",
            params={"server": "biorxiv", "ror_id": "03yrm5c26", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_biorxiv_publisher_search_success(monkeypatch, paper_search_app):
    def _fake_publisher(publisher_prefix, from_date, to_date, offset, limit, recent_days, recent_count, lookahead=False):

        items = [{
            "biorxiv_doi": "10.1101/2024.02.02.234567",
            "published_doi": "10.7554/eLife.99999",
            "published_journal": "eLife",
            "preprint_platform": "biorxiv",
            "preprint_title": "Publisher Mapped Preprint",
            "preprint_authors": "Doe, J.; Roe, R.",
            "preprint_category": "cell biology",
            "preprint_date": "2024-02-02",
            "published_date": "2024-03-01",
            "preprint_abstract": "Test",
        }]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "search_biorxiv_publisher", _fake_publisher)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv/publisher",
            params={"publisher_prefix": "10.7554", "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.mark.asyncio
async def test_biorxiv_pub_search_success(monkeypatch, paper_search_app):
    def _fake_pub(from_date, to_date, offset, limit, recent_days, recent_count, lookahead=False):

        items = [{
            "biorxiv_doi": "10.1101/2024.04.04.456789",
            "published_doi": "10.7554/eLife.88888",
            "published_journal": "eLife",
            "preprint_platform": "biorxiv",
            "preprint_title": "Published Article Detail",
            "preprint_authors": "Doe, J.; Roe, R.",
            "preprint_category": "genetics",
            "preprint_date": "2024-04-04",
            "published_date": "2024-05-01",
            "preprint_abstract": "Test",
        }]
        return items, 1, None

    from tldw_Server_API.app.core.Third_Party import BioRxiv as _Bio
    monkeypatch.setattr(_Bio, "search_biorxiv_pub", _fake_pub)

    async with AsyncClient(transport=ASGITransport(app=paper_search_app), base_url="http://test") as client:
        r = await client.get(
            "/api/v1/paper-search/biorxiv/pub",
            params={"recent_days": 7, "page": 1, "results_per_page": 10},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["total_results"] == 1
        assert len(data["items"]) == 1
        assert data["pagination"] == {
            "mode": "page",
            "page": 1,
            "per_page": 10,
            "total": 1,
            "total_pages": 1,
            "has_more": False,
        }


@pytest.fixture
def paper_http(monkeypatch):
    """Serve provider HTTP requests offline while exercising the real adapter and JSON reader."""

    def install(handler):
        def request(_adapter, *, client=None, **kwargs):
            with Client(transport=MockTransport(handler)) as offline:
                return offline.request(**kwargs)

        monkeypatch.setattr(http_client.HttpxAdapter, "request", request)

    return install


@pytest.fixture
async def paper_client(paper_search_app):
    async with AsyncClient(
        transport=ASGITransport(app=paper_search_app), base_url="http://test/api/v1/paper-search/"
    ) as client:
        yield client


@pytest.mark.parametrize("status", [401, 429, 503])
@pytest.mark.asyncio
async def test_normalized_paper_http_failures(paper_http, paper_client, monkeypatch, status):
    paper_http(lambda _: Response(status, json={"message": "private upstream diagnostics"}))
    monkeypatch.setenv("ELSEVIER_API_KEY", "test-key")

    for route, params in [
        ("acm/by-doi", {"doi": "10.1000/test"}),
        ("wiley/by-doi", {"doi": "10.1000/test"}),
        ("scopus", {"q": "climate"}),
        ("scopus/by-doi", {"doi": "10.1000/test"}),
        ("figshare", {"q": "climate"}),
        ("figshare/by-id", {"article_id": "42"}),
        ("zenodo", {"q": "climate"}),
        ("zenodo/by-id", {"record_id": "42"}),
        ("zenodo/by-doi", {"doi": "10.1000/test"}),
    ]:
        response = await paper_client.get(route, params=params)
        assert (response.status_code, response.json()) == (status, {"detail": "Upstream provider request failed"}), (
            route
        )

    for search in (Crossref.search_crossref, OpenAlex.search_openalex):
        items, total, error = search("climate", 0, 2)
        assert (items, total) == (None, 0)
        assert str(status) in error
        assert "private" not in error
    item, error = OpenAlex.get_openalex_by_doi("10.1000/test")
    assert item is None and str(status) in error

    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        for venue in ("acm", "wiley"):
            response = await paper_client.get(venue, params={"q": "climate"})
            assert response.status_code == 200
            assert response.json()["items"] == []
            assert any(
                f"{venue.lower()} search upstream error" in message.lower() and str(status) in message
                for message in messages
            )
    finally:
        logger.remove(sink)
    assert all("private upstream diagnostics" not in message for message in messages)


@pytest.mark.asyncio
async def test_paper_details_empty_and_identified_results(paper_http, paper_client, monkeypatch):
    monkeypatch.setenv("ELSEVIER_API_KEY", "test-key")
    for route, params, body in [
        ("acm/by-doi", {"doi": "10.1000/test"}, {"message": {"DOI": "10.1000/test", "title": ["A paper"]}}),
        (
            "scopus/by-doi",
            {"doi": "10.1000/test"},
            {"search-results": {"entry": [{"eid": "S1", "dc:title": "A paper"}]}},
        ),
        ("figshare/by-id", {"article_id": "42"}, {"id": 42, "title": "A paper"}),
        ("zenodo/by-id", {"record_id": "42"}, {"id": 42, "metadata": {"title": "A paper"}}),
    ]:
        paper_http(lambda _, body=body: Response(200, json=body))
        response = await paper_client.get(route, params=params)
        assert response.status_code == 200
        assert response.json()["title"] == "A paper"
        paper_http(lambda _: Response(404, json={"message": "missing"}))
        assert (await paper_client.get(route, params=params)).status_code == 404

    assert OpenAlex.get_openalex_by_doi("10.1000/test") == (None, None)
    paper_http(lambda _: Response(200, json={"id": "W1", "title": "A paper"}))
    item, error = OpenAlex.get_openalex_by_doi("10.1000/test")
    assert error is None and item["id"] == "W1"
    for search, payload in (
        (Crossref.search_crossref, {"message": {"items": [], "total-results": 0}}),
        (OpenAlex.search_openalex, {"results": [], "meta": {"count": 0}}),
    ):
        paper_http(lambda _, body=payload: Response(200, json=body))
        assert search("climate", 0, 2) == ([], 0, None)


@pytest.mark.parametrize("count", [0, 4, 5, 9])
@pytest.mark.asyncio
async def test_figshare_array_pages_reach_every_id(paper_http, paper_client, count):
    rows = [{"id": n, "title": f"Paper {n}"} for n in range(1, count + 1)]
    calls = []

    def serve(request):
        page = int(request.url.params["page"])
        size = int(request.url.params["page_size"])
        calls.append((page, size))
        return Response(200, json=rows[(page - 1) * size : page * size])

    paper_http(serve)
    seen = []
    for page in range(1, max(1, (count + 1) // 2) + 1):
        calls.clear()
        response = await paper_client.get("figshare", params={"q": "paper", "page": page, "results_per_page": 2})
        assert response.status_code == 200
        data = response.json()
        seen.extend(int(item["id"]) for item in data["items"])
        assert data["pagination"]["has_more"] is (page * 2 < count)
        assert data["total_results"] == data["pagination"]["total"]
        assert data["total_pages"] == data["pagination"]["total_pages"]
        assert data["total_results"] in (None, count)
        if not data["pagination"]["has_more"]:
            assert data["total_results"] == count
        assert calls[0] == (page, 2)
        assert len(calls) <= 2
    assert seen == list(range(1, count + 1))


@pytest.mark.parametrize("field", ["items", "results"])
@pytest.mark.asyncio
async def test_figshare_wrapped_total_and_doi_lookup(paper_http, paper_client, field):
    row = {"id": 7, "doi": "10.1000/test", "title": "A paper"}
    calls = []

    def serve(request):
        body = json.loads(request.content)
        calls.append(body)
        if body.get("search_for") == ":doi: 10.1000/test":
            return Response(200, json=[row])
        return Response(200, json={field: [row], "total": 100})

    paper_http(serve)
    response = await paper_client.get("figshare", params={"page": 2, "results_per_page": 1})
    assert response.status_code == 200
    assert response.json()["pagination"] == {
        "mode": "page",
        "page": 2,
        "per_page": 1,
        "total": 100,
        "total_pages": 100,
        "has_more": True,
    }
    assert len(calls) == 1
    found = await paper_client.get("figshare/by-doi", params={"doi": row["doi"]})
    assert found.status_code == 200
    assert found.json()["id"] == "7"
    assert calls[-1] == {"search_for": ":doi: 10.1000/test"}


@pytest.mark.parametrize("total", [7, {"value": 7}, 0, {"value": 0}])
@pytest.mark.asyncio
async def test_zenodo_scalar_and_structured_totals(paper_http, paper_client, total):
    expected = total if isinstance(total, int) else total["value"]
    hits = [{"id": 1, "metadata": {"title": "A paper"}}] if expected else []
    paper_http(lambda _: Response(200, json={"hits": {"hits": hits, "total": total}}))
    response = await paper_client.get("zenodo", params={"results_per_page": 2})
    assert response.status_code == 200
    assert response.json()["total_results"] == expected
    assert response.json()["pagination"]["has_more"] is (expected > 2)


@pytest.mark.parametrize(
    "wrap", [lambda rows: rows, lambda rows: {"hits": rows}, lambda rows: {"hits": {"hits": rows}}]
)
def test_zenodo_compatibility_without_total(paper_http, wrap):
    row = {"id": 42, "metadata": {"title": "A paper"}}
    paper_http(lambda _: Response(200, json=wrap([row])))
    items, total, error = Zenodo.search_records("paper", 1, 10)
    assert error is None and total == 1
    assert [item["id"] for item in items] == ["42"]


@pytest.mark.parametrize("payload", [{}, {"hits": {}}, {"hits": {"hits": "bad"}}, {"hits": {"hits": [], "total": {}}}])
@pytest.mark.asyncio
async def test_zenodo_malformed_envelope_is_provider_error(paper_http, paper_client, payload):
    paper_http(lambda _: Response(200, json=payload))
    response = await paper_client.get("zenodo")
    assert response.status_code == 502
    assert response.json() == {"detail": "Upstream provider request failed"}


def test_paper_raw_json_keeps_upstream_envelopes(paper_http):
    body = {"error": "fixture error"}
    paper_http(lambda _: Response(429, json=body))
    assert Figshare.get_article_raw("42") == (body, None)
    assert Zenodo.get_record_raw("42") == (body, None)


@pytest.mark.parametrize("payload, expected_total", [([], None), ({"items": [], "total": 0}, 0)])
@pytest.mark.asyncio
async def test_figshare_empty_later_page_preserves_total_uncertainty(paper_http, paper_client, payload, expected_total):
    paper_http(lambda _: Response(200, json=payload))
    response = await paper_client.get("figshare", params={"page": 11, "results_per_page": 2})
    assert response.status_code == 200
    assert response.json()["pagination"] == {
        "mode": "page",
        "page": 11,
        "per_page": 2,
        "total": expected_total,
        "total_pages": expected_total,
        "has_more": False,
    }


@pytest.mark.asyncio
async def test_figshare_failed_lookahead_is_reported(paper_http, paper_client):
    def serve(request):
        if request.url.params["page"] == "1":
            return Response(200, json=[{"id": 1}])
        return Response(429, json={"diagnostics": "fixture detail"})

    paper_http(serve)
    response = await paper_client.get("figshare", params={"results_per_page": 1})
    assert (response.status_code, response.json()) == (429, {"detail": "Upstream provider request failed"})
