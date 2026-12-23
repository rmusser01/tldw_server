"""Reference imports resolve complete bibliographic identities on native catalogs."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.api import create_document_version
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.External_Sources import reference_manager_import as importer
from tldw_Server_API.app.core.External_Sources.reference_manager_types import NormalizedReferenceItem

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def catalog(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(str(tmp_path / "catalog.db"), client_id="401", backend=backend)
    try:
        assert db.backend_type == (BackendType.POSTGRESQL if request.param == "postgres" else BackendType.SQLITE)
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def _add(db, key, title, metadata):
    media_id, _, _ = db.add_media_with_keywords(
        url=f"https://example.org/doc/{key}",
        title=title,
        media_type="document",
        content=f"Content of {key}",
        safe_metadata=json.dumps(metadata),
        keywords=[],
    )
    assert media_id is not None
    return media_id


def _item(title, authors="Ada Smith", year="2020"):
    return NormalizedReferenceItem(
        provider="zotero", provider_item_key="remote-key", title=title, authors=authors, year=year
    )


@pytest.mark.parametrize("newer_count", [25, 64], ids=["position-26", "position-65"])
def test_same_title_reuses_only_matching_author_and_year(catalog, newer_count):
    item = _item("Shared paper title")
    first = _add(catalog, "oldest", item.title, {"authors": item.authors, "year": 2020})
    for i in range(newer_count):
        _add(catalog, f"newer-{i}", item.title, {"authors": f"Other Author {i}", "year": 2020})

    assert importer._find_metadata_fingerprint_match(catalog, item) == {"media_id": first}
    assert importer._find_metadata_fingerprint_match(catalog, replace(item, authors="Missing Author")) is None
    assert importer._find_metadata_fingerprint_match(catalog, replace(item, year="2021")) is None


def test_equal_catalog_fingerprints_choose_the_largest_media_id(catalog):
    item = _item("Duplicated title")
    metadata = {"authors": item.authors, "year": item.year}
    first = _add(catalog, "earlier", item.title, metadata)
    second = _add(catalog, "later", item.title, metadata)
    assert first < second
    assert importer._find_metadata_fingerprint_match(catalog, item) == {"media_id": second}


def test_escaped_legacy_metadata_matches_normalized_unicode_without_a_literal_title_hit(catalog):
    media_id = _add(
        catalog, "legacy", "Old upload filename", {"title": "ＡＩ：日本語", "authors": "渡辺; 李", "year": 2020}
    )
    assert importer._find_metadata_fingerprint_match(catalog, _item("ai 日本語", "渡辺")) == {"media_id": media_id}
    assert importer._find_metadata_fingerprint_match(catalog, _item("ai 中文", "渡辺")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "doi", "expected"),
    [
        ({"media_id": 1}, {"media_id": 2}, ("same_provider_item", 1)),
        (None, {"media_id": 2}, ("doi", 2)),
        (None, None, ("file_hash", 3)),
    ],
)
async def test_stronger_reference_identity_skips_lower_lookups(monkeypatch, provider, doi, expected):
    def forbid_lookup(*args):
        pytest.fail("a lower-ranked lookup ran after an exact match")

    monkeypatch.setattr(
        importer, "_find_file_hash_match", forbid_lookup if provider or doi else lambda *args: {"media_id": 3}
    )
    monkeypatch.setattr(importer, "_find_metadata_fingerprint_match", forbid_lookup)
    result = await importer._resolve_reference_item_match(
        object(),
        item=_item("Match"),
        same_provider_item=provider,
        doi_match=doi,
        content_hash="digest",
    )
    assert result == expected


def test_fingerprint_uses_current_active_version(catalog):
    old = _item("Historical title")
    media_id = _add(catalog, "revised", old.title, {"authors": old.authors, "year": old.year})
    create_document_version(
        catalog,
        media_id,
        "new revision",
        safe_metadata=json.dumps({"title": "Revised title", "authors": old.authors, "year": old.year}),
    )
    assert importer._find_metadata_fingerprint_match(catalog, old) is None
    assert importer._find_metadata_fingerprint_match(catalog, replace(old, title="Revised title")) == {
        "media_id": media_id
    }


def test_indexed_doi_lookup_and_active_media_boundary(catalog):
    item = replace(_item("Bound work"), doi="10.1000/selected")
    media_id = _add(catalog, "with-doi", item.title, {"authors": item.authors, "year": item.year})
    create_document_version(catalog, media_id, "indexed version", safe_metadata=json.dumps({"doi": item.doi}))
    assert importer._find_doi_match(catalog, item) == {"media_id": media_id}
    assert catalog.mark_as_trash(media_id)
    assert importer._find_doi_match(catalog, item) is None


@pytest.mark.postgres
def test_postgres_catalog_lookup_stays_with_the_import_owner(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    mine = MediaDatabase(":memory:", client_id="401", backend=backend)
    other = MediaDatabase(":memory:", client_id="402", backend=backend)
    item = replace(_item("Another owner"), doi="10.1000/other")
    try:
        with scoped_context(user_id=402, is_admin=True):
            foreign = _add(other, "foreign", item.title, {"authors": item.authors, "year": item.year})
            create_document_version(
                other,
                foreign,
                "indexed",
                safe_metadata=json.dumps(
                    {
                        "doi": item.doi,
                        "authors": item.authors,
                        "year": item.year,
                    }
                ),
            )
        with scoped_context(user_id=401, is_admin=True):
            assert mine.execute_query("SELECT id FROM Media WHERE id = ?", (foreign,)).fetchone()
            assert importer._find_metadata_fingerprint_match(mine, item) is None
            assert importer._find_doi_match(mine, item) is None
    finally:
        mine.close_connection()
        other.close_connection()
        backend.get_pool().close_all()
