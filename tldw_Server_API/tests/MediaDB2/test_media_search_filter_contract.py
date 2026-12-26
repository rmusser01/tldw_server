"""Search contracts shared by SQLite and PostgreSQL under a restricted owner."""

from datetime import datetime

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import FTSQueryTranslator
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def search_store(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=17, is_admin=True):
        db = MediaDatabase(str(tmp_path / "search.sqlite"), client_id="17", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()


@pytest.fixture
def corpus(search_store, request):
    """A title, content, author and type match, a nonmatch and a foreign match."""
    rows = (
        ("title", "Rowan manual", "North hill", "Elm", "document", "2026-09-12", ["canopy"]),
        ("content", "Field ledger", "Rowan leaf", "Ash", "document", "2026-09-19", ["canopy", "archive"]),
        ("author", "Tree survey", "West trail", "Rowan Gray", "audio", "2026-09-23", ["canopy"]),
        ("type", "Tree film", "Lake shore", "Alder", "rowan", "2026-09-25", []),
        ("other", "Elm index", "Stone path", "Pine", "document", "2026-09-28", ["canopy"]),
        ("foreign", "Rowan inventory", "Rowan tree", "Rowan", "document", "2026-09-12", []),
    )
    with scoped_context(user_id=29, is_admin=True):
        foreign_store = MediaDatabase(search_store.db_path_str, client_id="29", backend=search_store.backend)
    request.addfinalizer(foreign_store.close_connection)
    records = {}
    for label, title, content, author, media_type, date, keywords in rows:
        owner = 29 if label == "foreign" else 17
        writer = foreign_store if label == "foreign" else search_store
        with scoped_context(user_id=owner):
            media_id, media_uuid, _ = writer.add_media_with_keywords(
                title=title,
                content=content,
                author=author,
                media_type=media_type,
                ingestion_date=date,
                keywords=keywords,
                owner_user_id=owner,
            )
        assert media_id and media_uuid
        records[label] = (media_id, media_uuid)
    return records


def test_matches_exactly_the_selected_fields(search_store, corpus):
    for fields, labels in (
        (["title"], ["title"]),
        (["content"], ["content"]),
        (["author"], ["author"]),
        (["type"], ["type"]),
        (["title", "content"], ["title", "content"]),
        (["title", "author"], ["title", "author"]),
        (["content", "author"], ["content", "author"]),
        (["title", "content", "author", "type"], ["title", "content", "author", "type"]),
        (["unknown"], []),
    ):
        with scoped_context(user_id=17):
            rows, total = search_store.search_media_db("rowan", search_fields=fields)
        assert ({row["id"] for row in rows}, total) == ({corpus[label][0] for label in labels}, len(labels)), fields


def test_negative_term_in_an_unselected_title_keeps_the_content_match(search_store, corpus):
    query = "rowan & !ledger" if search_store.backend_type == BackendType.POSTGRESQL else "rowan NOT ledger"
    with scoped_context(user_id=17):
        rows, total = search_store.search_media_db(query, search_fields=["content"], sort_by="relevance")
    assert ([row["id"] for row in rows], total) == ([corpus["content"][0]], 1)


def test_content_phrase_survives_a_title_that_uses_up_its_postgres_positions(search_store):
    with scoped_context(user_id=17):
        media_id, _, _ = search_store.add_media_with_keywords(
            title="silver birch maple oak " * 260,
            content="silver maple",
            media_type="document",
            owner_user_id=17,
        )
        pages = [
            search_store.search_media_db(
                '"silver maple"',
                search_fields=["content"],
                sort_by="relevance",
                results_per_page=1,
                page=page,
            )
            for page in (1, 2)
        ]
    assert [total for _, total in pages] == [1, 1]
    assert [row["id"] for rows, _ in pages for row in rows] == [media_id]


@pytest.mark.parametrize("query", ["rowan", "ro"])
def test_short_and_full_terms_bind_each_filter_before_pagination(search_store, corpus, query):
    for filters, labels in (
        ({"media_ids_filter": [corpus["author"][0]]}, ["author"]),
        ({"media_ids_filter": [corpus["content"][1]]}, ["content"]),
        ({"media_types": ["rowan"]}, ["type"]),
        ({"date_range": {"start_date": datetime(2026, 9, 24)}}, ["type"]),
        ({"date_range": {"end_date": datetime(2026, 9, 20)}}, ["title", "content"]),
        ({"must_have_keywords": ["archive"]}, ["content"]),
        ({"must_not_have_keywords": ["canopy"]}, ["type"]),
    ):
        for boosts in (None, {"title": 3, "content": 1}):
            with scoped_context(user_id=17):
                pages = [
                    search_store.search_media_db(
                        query,
                        search_fields=["title", "content", "author", "type"],
                        sort_by="relevance",
                        boost_fields=boosts,
                        results_per_page=1,
                        page=page,
                        **filters,
                    )
                    for page in range(1, len(labels) + 2)
                ]
            assert [total for _, total in pages] == [len(labels)] * len(pages), (query, filters)
            assert [len(rows) for rows, _ in pages] == [1] * len(labels) + [0]
            assert {row["id"] for rows, _ in pages for row in rows} == {corpus[label][0] for label in labels}


def test_boosts_rank_indexed_matches_before_author_only_hits(search_store, corpus):
    for boosts, order in (
        ({"title": 20, "content": 0.1}, ["title", "content", "author"]),
        ({"title": 0.1, "content": 20}, ["content", "title", "author"]),
    ):
        with scoped_context(user_id=17):
            rows, total = search_store.search_media_db(
                "rowan",
                search_fields=["title", "content", "author"],
                sort_by="relevance",
                boost_fields=boosts,
            )
        assert ([row["id"] for row in rows], total) == ([corpus[label][0] for label in order], 3)
        assert all("relevance_score" in row for row in rows)


def test_explicit_field_boosts_order_literal_matches_before_paging(search_store, corpus, monkeypatch):
    if search_store.backend_type == BackendType.POSTGRESQL:
        # An empty translation is the PostgreSQL repository's LIKE-only path.
        monkeypatch.setattr(FTSQueryTranslator, "normalize_query", lambda query, backend: "")
    else:
        search_store.execute_query("DROP TABLE media_fts", commit=True)
    for boosts, labels in (
        ({"title": 20, "content": 0.1}, ["title", "content", "author"]),
        ({"title": 0.1, "content": 20}, ["content", "title", "author"]),
    ):
        with scoped_context(user_id=17):
            pages = [
                search_store.search_media_db(
                    "rowan",
                    search_fields=["title", "content", "author"],
                    sort_by="relevance",
                    boost_fields=boosts,
                    results_per_page=1,
                    page=page,
                )
                for page in (1, 2, 3)
            ]
        assert [total for _, total in pages] == [3, 3, 3]
        rows = [row for page_rows, _ in pages for row in page_rows]
        assert [row["id"] for row in rows] == [corpus[label][0] for label in labels]
        assert all("_field_boost_sort" not in row for row in rows)


def test_author_phrase_without_an_indexed_phrase_gets_zero_fts_score(search_store):
    with scoped_context(user_id=17):
        phrase_id, _, _ = search_store.add_media_with_keywords(
            title="Specimen",
            content="silver maple",
            media_type="document",
            owner_user_id=17,
        )
        author_id, _, _ = search_store.add_media_with_keywords(
            title="Survey",
            content="maple maple silver silver",
            author="Silver Maple",
            media_type="document",
            owner_user_id=17,
        )
        for boosts in (None, {"content": 3}):
            rows, total = search_store.search_media_db(
                '"silver maple"',
                search_fields=["content", "author"],
                sort_by="relevance",
                boost_fields=boosts,
            )
            assert ([row["id"] for row in rows], total) == ([phrase_id, author_id], 2)
            assert rows[1]["relevance_score"] == 0.0


def test_numeric_and_uuid_filters_are_alternatives_inside_scope(search_store, corpus):
    first_id, first_uuid = corpus["title"]
    second_id, second_uuid = corpus["content"]
    hidden_id, hidden_uuid = corpus["foreign"]
    unknown_uuid = "00000000-0000-0000-0000-000000000000"
    for identifiers, expected in (
        ([first_id, second_uuid], {first_id, second_id}),
        (
            [first_id, first_uuid, first_id, second_uuid, hidden_id, hidden_uuid, 999999, unknown_uuid],
            {first_id, second_id},
        ),
        ([first_id, second_id], {first_id, second_id}),
        ([first_uuid, second_uuid], {first_id, second_id}),
        ([hidden_id, hidden_uuid, 999999, unknown_uuid], set()),
    ):
        with scoped_context(user_id=17):
            rows, total = search_store.search_media_db(None, media_ids_filter=identifiers)
        assert ({row["id"] for row in rows}, total, len(rows)) == (expected, len(expected), len(expected))


def test_title_directions_are_stable_across_pages_with_and_without_fts(search_store):
    titles = ["bRavo", "alpha", "alpha", "ZULU", "Alpha"]
    with scoped_context(user_id=17):
        by_id = {}
        for i, title in enumerate(titles):
            media_id, _, _ = search_store.add_media_with_keywords(
                title=title,
                content=f"shared phrase {i}",
                media_type="document",
                owner_user_id=17,
            )
            by_id[media_id] = title
        for query in (None, "shared"):
            orders = []
            for direction in ("asc", "desc"):
                pages = [
                    search_store.search_media_db(query, sort_by=f"title_{direction}", results_per_page=2, page=page)
                    for page in (1, 2, 3, 4)
                ]
                assert [total for _, total in pages] == [5, 5, 5, 5]
                assert [len(rows) for rows, _ in pages] == [2, 2, 1, 0]
                results = [row for rows, _ in pages for row in rows]
                assert all("_title_sort" not in row for row in results)
                ids = [row["id"] for row in results]
                assert set(ids) == set(by_id)
                assert [by_id[key].lower() for key in ids] == sorted(
                    map(str.lower, titles), reverse=direction == "desc"
                )
                equal_ids = [key for key in ids if by_id[key] == "alpha"]
                assert equal_ids == sorted(equal_ids, reverse=direction == "desc")
                orders.append(ids)
            assert orders[0] == list(reversed(orders[1]))


def test_explicit_search_operators_use_the_selected_field_index(search_store, corpus):
    """Both spellings select the same scoped rows, including the field-specific negation path."""
    with scoped_context(user_id=17):
        for query in ('"rowan leaf"', "rowan <-> leaf", "rowan NOT ledger", "ROWAN & !ledger", "row:*"):
            rows, total = search_store.search_media_db(query, search_fields=["content"])
            assert ([row["id"] for row in rows], total) == ([corpus["content"][0]], 1), query
        assert search_store.search_media_db('""') == ([], 0)
