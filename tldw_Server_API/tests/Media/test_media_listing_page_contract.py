"""Active and trashed listings share a bounded page and response contract."""

from collections import UserDict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.media import listing
from tldw_Server_API.app.api.v1.utils import cache as response_cache
from tldw_Server_API.app.core.DB_Management.media_db import api as media_api
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_lookup_repository import (
    MediaLookupRepository,
)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    db = MediaDatabase(str(tmp_path_factory.mktemp("listing") / "media.db"), client_id="1")
    try:
        with db.transaction():
            for i in range(206):
                media_id, _, _ = db.add_media_with_keywords(
                    title=f"Item {i}",
                    content=f"Source {i}",
                    media_type="article",
                )
                if i % 2:
                    db.mark_as_trash(media_id)
        yield db
    finally:
        db.close_connection()


@pytest.fixture
def client(library):
    app = FastAPI()
    app.include_router(listing.router, prefix="/media")
    app.dependency_overrides[listing.get_media_db_for_user] = lambda: library
    app.dependency_overrides[listing.get_request_user] = lambda: SimpleNamespace(id=1)
    with TestClient(app) as http:
        yield http


@pytest.mark.parametrize("path", ["/media/", "/media/trash"])
@pytest.mark.parametrize(("requested", "accepted"), [(10, 10), (100, 100), (10_000, 100)])
def test_listing_bounds_page_hydration_and_etag(library, client, monkeypatch, path, requested, accepted):
    query = Mock(wraps=library.execute_query)
    monkeypatch.setattr(library, "execute_query", query)
    hydrate = Mock(wraps=media_api.fetch_keywords_for_media_batch)
    validator = Mock(wraps=response_cache.generate_etag)
    monkeypatch.setattr(media_api, "fetch_keywords_for_media_batch", hydrate)
    monkeypatch.setattr(response_cache, "generate_etag", validator)
    params = {"results_per_page": requested, "include_keywords": True}
    response = client.get(path, params=params)
    assert response.status_code == 200
    payload = response.json()
    ids = [row["id"] for row in payload["items"]]
    assert len(ids) == accepted
    assert hydrate.call_count == 1
    assert hydrate.call_args.args[1] == ids
    limits = [call.args[1][-2:] for call in query.call_args_list if "LIMIT ? OFFSET ?" in call.args[0]]
    keyword_ids = [call.args[1][:-2] for call in query.call_args_list if "FROM MediaKeywords mk" in call.args[0]]
    assert limits == [(accepted, 0)]
    assert keyword_ids == [tuple(ids)]
    assert len(validator.call_args.args[0]["items"]) == accepted
    assert payload["keywords_available"] is True
    assert payload["pagination"]["results_per_page"] == payload["pagination"]["per_page"] == accepted
    assert payload["pagination"]["total_items"] == 103
    assert payload["pagination"]["total_pages"] == (103 + accepted - 1) // accepted
    cached = client.get(
        path, params={**params, "results_per_page": accepted}, headers={"If-None-Match": response.headers["etag"]}
    )
    assert (cached.status_code, cached.content) == (304, b"")
    following = client.get(path, params={**params, "page": 2}).json()["items"]
    assert len(following) == min(accepted, 103 - accepted)
    assert set(ids).isdisjoint(row["id"] for row in following)


@pytest.mark.parametrize("trash", [False, True])
def test_native_and_adapter_readers_bound_the_sql_page(library, trash):
    repo = MediaLookupRepository.from_legacy_db(library)
    read = repo.paginated_trash if trash else repo.paginated_files
    rows, pages, page, total = read(page=2, results_per_page=9999)
    assert (len(rows), pages, page, total) == (3, 2, 2, 103)
    method = "get_paginated_trash_files" if trash else "get_paginated_files"
    adapter = SimpleNamespace(**{method: Mock(return_value=([], 0, 2, 0))})
    getattr(listing._api, method)(adapter, page=2, results_per_page=9999)
    getattr(adapter, method).assert_called_once_with(page=2, results_per_page=100)


@pytest.mark.parametrize("trash", [False, True])
def test_row_shapes_and_keyword_failure(client, monkeypatch, trash):
    row = {"id": 1, "title": "A", "type": "audio", "status": "ready", "trash_date": "yesterday"}
    rows = [row, UserDict({**row, "id": "2"}), (3, "C", "pdf", None, "today"), {}, {**row, "id": "bad"}]
    method = "get_paginated_trash_files" if trash else "get_paginated_files"
    reader = Mock(return_value=(rows, 1, 1, 5))
    hydrate = Mock(side_effect=DatabaseError("unavailable"))
    monkeypatch.setattr(media_api, method, reader)
    monkeypatch.setattr(media_api, "fetch_keywords_for_media_batch", hydrate)
    path = "/media/trash" if trash else "/media/"
    response = client.get(path, params={"include_keywords": True})
    assert response.status_code == 200
    payload = response.json()
    assert payload["skipped_count"] == 2
    assert payload["keywords_available"] is False
    assert [item["id"] for item in payload["items"]] == [1, 2, 3]
    assert all(item["keywords"] == [] for item in payload["items"])
    assert hydrate.call_args.args[1] == [1, 2, 3]
    if trash:
        assert [item["deleted_at"] for item in payload["items"]] == ["yesterday", "yesterday", "today"]
        assert all("status" not in item for item in payload["items"])
    else:
        assert [item.get("status") for item in payload["items"]] == ["ready", "ready", None]
        assert all("deleted_at" not in item for item in payload["items"])
    reader.return_value = ([], 0, 1, 0)
    empty = client.get(path, params={"include_keywords": True}).json()
    assert empty["items"] == [] and empty["keywords_available"] is True
    assert "skipped_count" not in empty
    assert "keywords_available" not in client.get(path).json()
    assert hydrate.call_count == 1
