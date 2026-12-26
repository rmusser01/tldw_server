"""Canonical context expansion preserves source identity and exact locations."""

import asyncio
import hashlib
import threading
from contextlib import nullcontext
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document


class ParentReader:
    def __init__(self, content, *, visible=True, mapped=True):
        self.content = content
        self.visible = visible
        self.rows = []
        self.reads = []
        midpoint = len(content) // 2
        self.metadata = {
            "page_map_content_hash": hashlib.sha256(content.encode()).hexdigest() if mapped else "stale",
            "page_map": [
                {"page_number": 1, "start_char": 0, "end_char": midpoint, "printed_page_label": "12"},
                {"page_number": 2, "start_char": midpoint, "end_char": len(content), "printed_page_label": "13"},
            ],
        }

    def get_media_by_id(self, media_id, **kwargs):
        self.reads.append(("parent", media_id))
        return {"id": media_id, "content": "obsolete parent text"} if self.visible else None

    def get_scoped_media_by_id(self, media_id, **kwargs):
        return self.get_media_by_id(media_id, **kwargs)

    def get_document_version(self, **kwargs):
        self.reads.append(("version", kwargs["media_id"]))
        return {"content": self.content, "safe_metadata": self.metadata}

    def get_unvectorized_chunks_in_range(self, media_id, start_index, end_index):
        self.reads.append(("siblings", start_index, end_index))
        return [row for row in self.rows if start_index <= row["chunk_index"] <= end_index]


class OwnedParentReader(ParentReader):
    def __init__(self, content, **overrides):
        super().__init__(content)
        self.parent = {"id": 1, "type": "pdf", "title": "Owned policy source", "url": "owned-source.pdf", **overrides}

    def get_media_by_id(self, media_id, **kwargs):
        self.reads.append(("parent", media_id))
        return self.parent


def seed(content, start, end, **metadata):
    return Document(
        id="chunk-5",
        content=content[start:end],
        score=0.8,
        chunk_index=5,
        start_char=start,
        end_char=end,
        page_number=88,
        metadata={
            "media_id": "1",
            "chunk_index": 5,
            "start_char": start,
            "end_char": end,
            "page_number": 88,
            "page_spans": [{"page_number": 88}],
            **metadata,
        },
    )


async def expand(documents, db, **options):
    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import expand_media_context

    # Ordinary fixture cases run as the authenticated owner; visibility tests
    # supply their own narrowed scope and the missing-authority test calls directly.
    authority = nullcontext() if get_scope() is not None else scoped_context(user_id=1, is_admin=True)
    with authority:
        return await expand_media_context(
            documents,
            media_db=db,
            **{
                "enable_parent_expansion": True,
                "parent_context_size": 100,
                "include_sibling_chunks": False,
                "sibling_window": 1,
                **options,
            },
        )


@pytest.mark.asyncio
async def test_expands_truncated_sentence_from_current_version_with_exact_pages():
    content = "Introduction. " * 10 + "Move the office to the Department of Labor, subject to review. " + "After. " * 30
    start = content.index("Move")
    end = content.index(" Labor")
    original = seed(content, start, end)
    expanded, stats = await expand([original], ParentReader(content))
    result = expanded[0]
    assert "Department of Labor, subject to review." in result.content
    assert result.content == content[result.start_char : result.end_char]
    assert (result.id, result.score, result.chunk_index) == (original.id, original.score, original.chunk_index)
    assert result.metadata["matched_start_char"] == start and result.metadata["matched_end_char"] == end
    assert result.metadata["start_char"] == result.start_char and result.metadata["end_char"] == result.end_char
    assert result.page_number == result.metadata["page_spans"][0]["page_number"] != 88
    assert stats["context_expanded_count"] == 1
    assert original.content == content[start:end] and original.page_number == 88


@pytest.mark.asyncio
async def test_neighbors_extend_seed_without_repeating_or_crossing_section_bounds():
    content = "A" * 200 + "B" * 20 + "C" * 200
    db = ParentReader(content)
    db.rows = [
        {"chunk_index": index, "start_char": start, "end_char": end, "chunk_text": content[start:end]}
        for index, start, end in [(4, 0, 200), (5, 200, 220), (6, 220, 420)]
    ]
    result, stats = await expand(
        [seed(content, 200, 220, section_start=175, section_end=250)],
        db,
        enable_parent_expansion=False,
        include_sibling_chunks=True,
    )
    assert result[0].content == content[175:250]
    assert ("siblings", 4, 6) in db.reads
    assert stats["siblings_added_count"] == 2


@pytest.mark.asyncio
async def test_invalid_neighbor_offsets_do_not_expand():
    content = "A" * 200 + "B" * 20 + "C" * 200
    db = ParentReader(content)
    db.rows = [{"chunk_index": 6, "start_char": 220, "end_char": 420, "chunk_text": "outdated text"}]
    result, stats = await expand(
        [seed(content, 200, 220)], db, enable_parent_expansion=False, include_sibling_chunks=True
    )
    assert result[0].content == content[200:220] and stats["context_expanded_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("verification_only", [False, True])
async def test_hidden_parent_is_removed_before_any_version_or_neighbor_read(verification_only):
    db = ParentReader("secret", visible=False)
    result, stats = await expand([seed("secret", 0, 6)], db,
                                 enable_parent_expansion=not verification_only,
                                 include_sibling_chunks=not verification_only,
                                 verify_locations=verification_only)
    assert result == [] and stats["context_hidden_count"] == 1
    assert db.reads == [("parent", 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("verification_only", [False, True])
async def test_stale_seed_does_not_attach_unrelated_current_text(verification_only):
    db = ParentReader("Swapped pages have the same length.")
    original = seed("Original text has the same length!", 0, 20)
    result, stats = await expand([original], db, enable_parent_expansion=not verification_only,
                                 verify_locations=verification_only)
    assert result[0].content == original.content and stats["context_skipped_count"] == 1
    assert result[0].page_number is None and "page_spans" not in result[0].metadata


@pytest.mark.asyncio
async def test_stale_page_hash_drops_old_pages_when_expanding_valid_text():
    content = "Canonical source. " * 30
    result, _ = await expand([seed(content, 100, 120)], ParentReader(content, mapped=False))
    assert result[0].content == content[0:220]
    assert result[0].page_number is None and "page_number" not in result[0].metadata
    assert "page_spans" not in result[0].metadata


@pytest.mark.asyncio
async def test_disabled_flags_and_nonmedia_sources_do_not_read_parent():
    db = ParentReader("text")
    original = seed("text", 0, 4)
    result, _ = await expand([original], db, enable_parent_expansion=False)
    assert result == [original] and db.reads == []
    note = Document(id="note", content="private note", metadata={}, source=DataSource.NOTES)
    result, _ = await expand([note], db)
    assert result == [note] and db.reads == []


@pytest.mark.asyncio
async def test_notes_only_does_not_open_an_unavailable_media_database(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import media_context_expansion as mod

    def forbidden(*args, **kwargs):
        pytest.fail("Notes context must not open a media database")

    monkeypatch.setattr(mod, "managed_media_database", forbidden)
    note = Document(id="note", content="Note evidence", metadata={}, source=DataSource.NOTES)
    result, _ = await mod.expand_media_context(
        [note],
        media_db_path="unavailable.db",
        enable_parent_expansion=True,
        parent_context_size=100,
        include_sibling_chunks=True,
        sibling_window=1,
    )
    assert result == [note]


@pytest.mark.asyncio
async def test_cancellation_stops_before_loading_next_parent():
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    db = ParentReader("a" * 400)
    read = db.get_media_by_id

    def held(media_id, **kwargs):
        started.set()
        release.wait(2)
        result = read(media_id, **kwargs)
        finished.set()
        return result

    db.get_media_by_id = held
    task = asyncio.create_task(expand([seed(db.content, 100, 120), seed(db.content, 200, 220, media_id="2")], db))
    await asyncio.to_thread(started.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await asyncio.to_thread(finished.wait, 2)
    assert db.reads == [("parent", 1)]


@pytest.mark.asyncio
async def test_existing_database_path_loads_canonical_parent(tmp_path):
    from tldw_Server_API.app.core.DB_Management.media_db.media_database import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import expand_media_context

    path = tmp_path / "media.db"
    db = MediaDatabase(db_path=str(path), client_id="context-test")
    try:
        content = "One complete source sentence. " * 20
        media_id, _, _ = db.add_media_with_keywords(title="Source", media_type="document", content=content, keywords=[])
        with scoped_context(user_id=1, is_admin=True):
            result, _ = await expand_media_context(
                [seed(content, 100, 120, media_id=str(media_id))],
                media_db_path=str(path),
                enable_parent_expansion=True,
                parent_context_size=100,
                include_sibling_chunks=False,
                sibling_window=1,
            )
        assert result[0].content == content[:220]
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("visibility", "team_id", "org_id", "user_id", "is_admin", "allowed"),
    [
        ("personal", None, None, 1, False, False),
        ("team", 11, None, 1, False, False),
        ("org", None, 21, 1, False, False),
        ("personal", None, None, 2, False, True),
        ("team", 10, None, 1, False, True),
        ("org", None, 20, 1, False, True),
        ("personal", None, None, 1, True, True),
        ("personal", None, None, None, False, False),
    ],
)
async def test_cached_seed_rechecks_current_source_visibility_before_reading_context(
    media_database, monkeypatch, visibility, team_id, org_id, user_id, is_admin, allowed
):
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.RAG.rag_service import media_context_expansion as mod

    content = "Previously shared excerpt. Newly private details. " * 10
    media_id, _, _ = media_database.add_media_with_keywords(
        title="Visibility fixture", media_type="document", content=content, keywords=[], owner_user_id=2
    )
    media_database.share_media(media_id, "team", team_id=10)
    cached_seed = seed(content, 0, 26, media_id=str(media_id))
    with scoped_context(user_id=1, team_ids=[10], org_ids=[20]):
        initial, _ = await expand([cached_seed], media_database)
    assert initial

    media_database.share_media(media_id, visibility, team_id=team_id, org_id=org_id)
    reads = []
    get_version = mod.get_document_version
    get_neighbors = mod.get_unvectorized_chunks_in_range

    def read_version(*args, **kwargs):
        reads.append("version")
        return get_version(*args, **kwargs)

    def read_neighbors(*args, **kwargs):
        reads.append("neighbors")
        return get_neighbors(*args, **kwargs)

    monkeypatch.setattr(mod, "get_document_version", read_version)
    monkeypatch.setattr(mod, "get_unvectorized_chunks_in_range", read_neighbors)
    with scoped_context(user_id=user_id, team_ids=[10], org_ids=[20], is_admin=is_admin):
        result, stats = await expand([cached_seed], media_database, include_sibling_chunks=True)

    assert [doc.id for doc in result] == ([cached_seed.id] if allowed else [])
    assert reads == (["version", "neighbors"] if allowed else [])
    assert stats["context_hidden_count"] == int(not allowed)


@pytest.mark.asyncio
async def test_context_without_authority_cannot_read_canonical_parent(media_database):
    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import expand_media_context

    assert get_scope() is None
    content = "Unscoped fixture content. " * 10
    media_id, _, _ = media_database.add_media_with_keywords(
        title="No authority", media_type="document", content=content, keywords=[], owner_user_id=2
    )
    result, stats = await expand_media_context(
        [seed(content, 0, 20, media_id=str(media_id))], media_db=media_database,
        enable_parent_expansion=True, parent_context_size=100, include_sibling_chunks=False, sibling_window=1,
    )
    assert result == [] and stats["context_hidden_count"] == 1


@pytest.mark.asyncio
async def test_custom_reader_cannot_silently_ignore_scoped_lookup():
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    reader = ParentReader("Fixture content. " * 30)
    reader.get_scoped_media_by_id = None
    with scoped_context(user_id=1, is_admin=True), pytest.raises(TypeError, match="scoped"):
        await expand([seed(reader.content, 100, 120)], reader)
    assert reader.reads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("verification_only", [False, True])
@pytest.mark.parametrize("owner_type", ["pdf", "video"])
@pytest.mark.parametrize("cached_fields", [{}, {"title": "Spoofed title", "type": "unknown", "media_type": "video", "url": "https://untrusted.example/",
    "source_id": "99", "source_type": "notes", "source": "notes", "evidence_origin": "web_search"}, {"type": "pdf", "media_type": "pdf",
    "source_id": "99", "source_type": "notes", "source": "notes", "evidence_origin": "web_search"}])
async def test_old_and_new_vector_metadata_uses_verified_owning_row_without_extra_reads(verification_only, owner_type, cached_fields):
    content = "Canonical PDF policy paragraph. " * 20
    db = OwnedParentReader(content, type=owner_type)
    first, second = seed(content, 100, 120, **cached_fields), seed(content, 150, 170, **cached_fields)
    results, _ = await expand([first, second], db, enable_parent_expansion=not verification_only, verify_locations=verification_only)
    for result in results:
        assert {key: result.metadata[key] for key in ("media_id", "source_id", "source_type", "source", "evidence_origin", "type", "media_type", "title", "url")} == {
            "media_id": "1", "source_id": "1", "source_type": "media_db", "source": "media_db", "evidence_origin": "local_library",
            "type": owner_type, "media_type": owner_type, "title": "Owned policy source", "url": "owned-source.pdf"}
        assert result.content == content[result.start_char:result.end_char]
    assert (results[0].id, results[0].score, results[0].chunk_index) == (first.id, first.score, first.chunk_index)
    assert db.reads == [("parent", 1), ("version", 1)]
    assert first.metadata.get("title") == cached_fields.get("title")


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_fields", [{"deleted": True}, {"is_trash": True}, {"system_operation_id": "internal"}, {"id": 2}])
async def test_unusable_or_mismatched_owner_never_enriches_or_reads_version(parent_fields):
    content = "Hidden source text. " * 20
    db = OwnedParentReader(content, **parent_fields)
    result, stats = await expand([seed(content, 100, 120)], db, verify_locations=True)
    assert result == []
    assert stats["context_hidden_count"] == 1
    assert db.reads == [("parent", 1)]


@pytest.mark.asyncio
async def test_mismatched_seed_is_not_given_verified_parent_metadata():
    db = OwnedParentReader("Changed canonical paragraph. " * 20)
    original = seed("Old paragraph. " * 40, 100, 120)
    results, stats = await expand([original], db, verify_locations=True)
    assert results[0].content == original.content
    assert results[0].page_number is None and "page_spans" not in results[0].metadata
    assert "media_type" not in results[0].metadata and "title" not in results[0].metadata
    assert stats["context_skipped_count"] == 1
    assert db.reads == [("parent", 1), ("version", 1)]


@settings(max_examples=20, deadline=None)
@given(st.text(min_size=220, max_size=600), st.integers(min_value=100, max_value=2000))
def test_expansion_always_preserves_exact_substring_and_bounded_sides(content, budget):
    result, _ = asyncio.run(expand([seed(content, 100, 120)], ParentReader(content), parent_context_size=budget))
    expanded = result[0]
    assert expanded.content == content[expanded.start_char : expanded.end_char]
    assert 0 <= 100 - expanded.start_char <= budget and 0 <= expanded.end_char - 120 <= budget


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["complete", "section", "page", "budget", "ordinary", "disabled"])
async def test_vector_seed_inside_list_title_keeps_its_condition_and_actor(boundary):
    prior = "Unrelated text.\n\n"
    actor = "Until review, the board should:\n\n"
    lead = "- l **Transfer only the funds remaining after reimbursement to "
    if boundary == "budget":
        lead += "the appropriate " * 30
    if boundary == "ordinary":
        lead = "Another paragraph about "
    seed_text = "the reserve.** The board cannot retain these funds."
    start = len(prior + actor + lead)
    end = start + len(seed_text)
    text = prior + actor + lead + seed_text + "\n\n" + "z" * end
    db = OwnedParentReader(text)
    cut = start - 5 if boundary == "section" else 0
    if boundary == "page":
        db.metadata["page_map"][0]["end_char"] = start - 1
        db.metadata["page_map"][1]["start_char"] = start - 1
    doc = seed(text, start, end, retrieval_method="vector", section_start=cut, section_end=end)
    result, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                             finish_pdf_sentences=boundary != "disabled")
    # An ordinary clipped sentence regains its own start, but not the actor of another paragraph.
    expected = {"complete": len(prior), "ordinary": len(prior + actor)}.get(boundary, start)
    assert result[0].content == text[expected:end]
    assert result[0].metadata["page_spans"][0]["start_char"] == expected
    if expected != start:
        assert result[0].metadata["matched_start_char"] == start


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["complete", "section", "next_page", "new_paragraph", "budget", "disabled", "lexical"])
async def test_scoped_vector_excerpt_finishes_only_its_own_sentence(boundary):
    prefix = "The act establishes employee councils. 3. Amends labor "
    suffix = "law to let qualifying companies elect a non-voting board representative."
    if boundary == "new_paragraph":
        suffix = "\n\nUnrelated material starts here."
    if boundary == "budget":
        suffix = "a " * 200 + "long continuation."
    content = prefix + suffix + " Separate claims." + (" " * 200)
    db = OwnedParentReader(content)
    if boundary == "next_page":
        db.metadata["page_map"][0]["end_char"] = len(prefix) + 4
        db.metadata["page_map"][1]["start_char"] = len(prefix) + 4
    doc = seed(content, 0, len(prefix), retrieval_method="fts" if boundary == "lexical" else "vector",
               section_start=0, section_end=len(prefix) + 3 if boundary == "section" else len(content))
    result, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                             finish_pdf_sentences=boundary != "disabled")
    expected = prefix + suffix if boundary == "complete" else prefix
    assert result[0].content == expected
    assert result[0].end_char == result[0].metadata["end_char"] == len(expected)
    assert result[0].metadata["page_spans"][0]["end_char"] == len(expected)
    assert result[0].id == doc.id and doc.content == prefix


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["match", "irrelevant", "heading", "section", "page", "ordinary"])
async def test_comparison_follows_relevant_paragraphs_only_in_the_verified_section(stop):
    lead = "The chair manages the two offices."
    gap = "This is background." if stop != "heading" else "## Another contributor"
    detail = "The chair must clarify cabinet responsibilities."
    extra = "\n\n" + gap + "\n\n" + detail
    text = lead + extra + "\n\nSeparate." + " " * 300
    db = OwnedParentReader(text)
    if stop == "page":
        db.metadata["page_map"][0]["end_char"] = len(lead) + 6
        db.metadata["page_map"][1]["start_char"] = len(lead) + 6
    doc = seed(text, 0, len(lead), section_start=0, chunk_type="text",
               section_end=len(lead) + 8 if stop == "section" else len(text))
    query = {"irrelevant": "Compare food and vegetables.", "ordinary": "What are cabinet responsibilities?"}.get(
        stop, "Compare the chair and cabinet responsibilities."
    )
    result, stats = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                                 finish_pdf_sentences=True, query=query)
    expected = lead + extra if stop == "match" else lead
    assert result[0].content == expected
    assert result[0].metadata["page_spans"][0]["end_char"] == len(expected)
    assert stats["context_expanded_count"] == int(stop == "match")


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["same", "page", "section", "unrelated"])
async def test_scoped_vector_recovers_a_matching_paragraph_and_its_lead(scope):
    lead = "For fiscal year 2031 the city assigned $90 million, of which "
    hit = "$30 million goes to bridges."
    paragraph = "The bridge inspectors can issue repair notices."
    content = lead + hit + "\n\n" + paragraph + "\n\nAnother paragraph." + " " * 400
    db = OwnedParentReader(content)
    end = len(lead + hit)
    if scope == "page":
        db.metadata["page_map"][0]["end_char"] = end
        db.metadata["page_map"][1]["start_char"] = end
    doc = seed(content, len(lead), end, retrieval_method="vector", section_start=0,
               section_end=end if scope == "section" else len(content))
    query = "What can bridge inspectors do for fiscal year 2031?" if scope != "unrelated" else "Who manages airports?"
    result, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                             finish_pdf_sentences=True, query=query)
    expected = lead + hit  # A cut sentence is always finished; the next paragraph must match the question.
    if scope == "same":
        expected += "\n\n" + paragraph
    assert result[0].content == expected
    assert content[result[0].start_char:result[0].end_char] == expected
    assert result[0].metadata["page_spans"][0]["end_char"] == result[0].end_char


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["none", "section", "page", "stale", "not_scoped", "other", "wrong_columns"])
async def test_owned_pdf_table_recovers_rows_within_verified_boundaries(limit):
    header = "|Route|Fare|\n|---|---|\n"
    hit = "|North|8|"
    missing = "|South|6<br>weekdays|" if limit != "wrong_columns" else "|South|6|night|"
    table = header + hit + "\n" + missing
    content = "Schedule\n\n" + table + "\n\n|Other|15|" + " " * 300
    db = OwnedParentReader(content, type="text" if limit == "other" else "pdf")
    start = content.index(hit)
    end = start + len(hit)
    if limit == "page":
        db.metadata["page_map"][0]["end_char"] = end
        db.metadata["page_map"][1]["start_char"] = end
    if limit == "stale":
        db.metadata["page_map_content_hash"] = "stale"
    doc = seed(content, start, end, chunk_type="table", section_start=start if limit == "section" else 0,
               section_end=end if limit == "section" else len(content))
    result, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                             finish_pdf_sentences=limit != "not_scoped")
    expected = {"none": table, "page": header + hit, "wrong_columns": header + hit}.get(limit, hit)
    row = result[0]
    assert row.content == content[row.start_char:row.end_char] == expected
    if expected != hit:
        assert (row.metadata["matched_start_char"], row.metadata["matched_end_char"]) == (start, end)
        assert row.metadata["page_spans"][0]["end_char"] == row.end_char


@pytest.mark.asyncio
async def test_table_row_budget_never_adds_a_fragment_or_leaks_a_second_table():
    hit = "|tin|2|"
    giant = "|ore|" + "n" * 2100 + "|"
    content = giant + "\n" + hit + "\n|zinc|4|\n|New|Cost|\n|---|---|\n|lead|6|\n" + " " * 2500
    doc = seed(content, content.index(hit), content.index(hit) + len(hit), chunk_type="table")
    result, _ = await expand([doc], OwnedParentReader(content), enable_parent_expansion=False,
                             verify_locations=True, finish_pdf_sentences=True)
    assert result[0].content == hit + "\n|zinc|4|"


@given(budget=st.integers(min_value=0, max_value=3500), size=st.integers(min_value=1, max_value=950))
def test_table_neighbors_preserve_seed_and_respect_shared_character_budget(budget, size):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _table_neighbors

    line = "|a|" + "x" * size + "|"
    text = "\n".join([line] * 19)
    start = (len(line) + 1) * 9
    end = start + len(line)
    low, high = _table_neighbors(text, start, end, 0, len(text), [{"start_char": 0, "end_char": len(text)}], budget)
    assert 0 <= low <= start < end <= high <= len(text)
    assert start - low + high - end <= budget
    assert all(item == line for item in text[low:high].splitlines())


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["present", "missing", "ambiguous", "unscoped", "hidden", "stale", "other", "cross_page", "covered"])
async def test_explicit_table_locator_uses_only_unambiguous_verified_pdf_rows(case):
    intro = "The index mentions Table 8b. City routes\n\n"
    wrong = "**Table 8. Timetables**\n\n|City|Fare|\n|---|---|\n|Vale|30|\n\n"
    table = "(Fares in cents)\n\n### **Table 8b. City routes**\n\n|City|Fare|\n|---|---|\n|Vale|25|\n|Grove|40|"
    content = intro + wrong + table + "\n\nEnd of appendix.\n" + (table if case == "ambiguous" else "") + " " * 700
    db = OwnedParentReader(content, type="text" if case == "other" else "pdf")
    if case == "hidden":
        db.parent["deleted"] = True
    if case == "stale":
        db.metadata["page_map_content_hash"] = "stale"
    if case == "cross_page":
        pos = content.index("|City", len(intro + wrong))
        db.metadata["page_map"][0]["end_char"] = pos
        db.metadata["page_map"][1]["start_char"] = pos
    first = seed(content, 0, len(intro), retrieval_method="vector")
    if case == "covered":
        first = seed(content, len(intro + wrong), len(intro + wrong + table))
    query = "Read Table 8c" if case == "missing" else "What fares does Table 8B list?"
    result, _ = await expand([first], db, enable_parent_expansion=False, verify_locations=True,
                             finish_pdf_sentences=case != "unscoped", query=query)
    if case == "hidden":
        assert not result
        return
    assert len(result) == 1
    hit = result[0]
    if case != "present":
        assert hit.id == first.id and hit.content == first.content
        return
    assert hit.content == content[hit.start_char:hit.end_char] == table
    assert hit.metadata["page_spans"][0]["start_char"] == hit.start_char
    assert hit.metadata["media_id"] == "1" and hit.id != first.id
    assert "chunk_index" not in hit.metadata and hit.chunk_index is None


@pytest.mark.asyncio
async def test_explicit_table_does_not_truncate_a_row_or_replace_a_different_source():
    intro = "A general description of short routes."
    title = "# Table 13.4 — Long routes"
    rows = "|Route|Time|\n|---|---|\n|Central|25|"
    content = intro + "\n\n" + title + "\n" + rows + "\n|West|" + "a" * 3700 + "|\n" + " " * 4500
    db = OwnedParentReader(content)
    original = seed(content, 0, len(intro), retrieval_method="vector")
    unrelated = Document(id="personal", content="My journal", metadata={}, source=DataSource.NOTES)
    opts = {
        "enable_parent_expansion": False,
        "verify_locations": True,
        "finish_pdf_sentences": True,
        "query": "Look up Table 13.4.",
    }
    result, _ = await expand([original, unrelated], db, **opts)
    assert [d.id for d in result] == [original.id, unrelated.id]
    result, _ = await expand([original], db, **opts)
    assert result[0].content == title + "\n" + rows

@pytest.mark.asyncio
@pytest.mark.parametrize("query, label, row", [
    ("Read Table 9-4", "9", "|Port|18|"),
    ("Read Table 9", "9-4", "|Port|18|"),
    ("Read Table 9", "9.4", "|Port|18|"),
    ("Compare Table 9 and Table 5", "9", "|Port|18|"),
    ("Read Table 9", "9", "|Port|18|12|"),
    ("Read Table 9", "9", "|---|---|"),
    ("Read Table 9", "9", "|Port|18|\n\nTable 9. Inland\n|Town|Toll|\n|---|---|\n|" + "X" * 3200 + "|21|"),
])
async def test_table_locator_declines_partial_labels_ambiguous_or_invalid_tables(query, label, row):
    intro = "General port access."
    content = f"{intro}\nTable {label}. Port tolls\n|Town|Toll|\n|---|---|\n{row}\n" + " " * 4500
    first = seed(content, 0, len(intro), retrieval_method="vector")
    result, _ = await expand([first], OwnedParentReader(content), enable_parent_expansion=False,
                             verify_locations=True, finish_pdf_sentences=True, query=query)
    assert [doc.id for doc in result] == [first.id]


@pytest.mark.asyncio
async def test_table_locator_preserves_other_ranks_when_replacing_redundant_row():
    intro = "The route network.\nPort closures.\n"
    row = "|Bay|11|"
    table = "Table 3. Routes\n|Port|Time|\n|---|---|\n" + row
    content = intro + table + "\n" + " " * 400
    row_start = content.index(row)
    hits = [
        seed(content, 0, intro.index("\n"), retrieval_method="vector"),
        seed(content, row_start, row_start + len(row)),
        seed(content, intro.index("\n") + 1, len(intro) - 1),
    ]
    result, _ = await expand(hits, OwnedParentReader(content), enable_parent_expansion=False,
                             verify_locations=True, finish_pdf_sentences=True, query="Show Table 3.")
    assert [doc.content for doc in result] == [table, hits[0].content, hits[2].content]

@pytest.mark.asyncio
async def test_table_locator_stops_before_new_header_and_preserves_search_score():
    intro = "Nearby port locations."
    table = "Table 2. Docks\n|Port|Dock|\n|---|---|\n|Vale|5|"
    content = intro + "\n" + table + "\n|Ship|Tonnage|\n|---|---|\n|Wind|91|\n" + " " * 240
    first = seed(content, 0, len(intro), retrieval_method="vector")
    result, _ = await expand([first], OwnedParentReader(content), enable_parent_expansion=False,
                             verify_locations=True, finish_pdf_sentences=True, query="Read Table 2")
    assert result[0].content == table
    assert result[0].score == first.score


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["recover", "unrelated", "ambiguous", "unmapped", "already", "page", "table", "plain"])
async def test_missing_topic_requires_a_unique_related_paragraph_in_scoped_pdf_search(case):
    intro = "Garden permits are reviewed annually."
    paragraph = "The council may waive permit charges after frost damage to seedlings."
    if case == "unrelated":
        paragraph = "The nursery had seedlings on display."
    if case == "table":
        paragraph = "|Garden permits|seedlings|"
    text = intro + "\n\nOffice locations.\n\n" + paragraph + "\n\n" + ("Another permit for seedlings." if case == "ambiguous" else "")
    text += " " * 650
    db = OwnedParentReader(text)
    start = text.index(paragraph)
    if case == "unmapped":
        db.metadata["page_map_content_hash"] = "bad"
    if case == "page":
        db.metadata["page_map"][0]["end_char"] = start + 5
        db.metadata["page_map"][1]["start_char"] = start + 5
    docs = [seed(text, 0, len(intro), retrieval_method="vector"), seed(text, 0, len(intro))]
    if case == "already":
        docs[1] = seed(text, start, start + len(paragraph))
    query = "Summarize the garden permit rules. Explain the exception for seedlings."
    got, _ = await expand(docs, db, enable_parent_expansion=False, verify_locations=True,
                          finish_pdf_sentences=case != "plain", query=query)
    assert len(got) == 2 and got[0].content == intro
    if case == "recover":
        assert got[1].content == paragraph == text[got[1].start_char:got[1].end_char]
        assert got[1].page_number == 1
        assert got[1].metadata["media_id"] == "1" and got[1].chunk_index is None
    else:
        assert [doc.content for doc in got] == [doc.content for doc in docs]


@pytest.mark.asyncio
async def test_missing_topic_keeps_the_only_result_for_another_requested_detail():
    intro = "Archived correspondence."
    second = "The closing date is April 1."
    text = intro + "\n\nUnrelated.\n\n" + second + "\n\nGarden permits cover seedlings.\n\n" + " " * 500
    start = text.index(second)
    docs = [seed(text, 0, len(intro), retrieval_method="vector"), seed(text, start, start + len(second))]
    got, _ = await expand(docs, OwnedParentReader(text), enable_parent_expansion=False, verify_locations=True,
                          finish_pdf_sentences=True, query="Summarize the garden rules for seedlings. Give the closing date.")
    assert second in [doc.content for doc in got]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unique", "duplicate", "different", "short", "next_page", "unbound"])
async def test_named_caption_includes_the_final_row_only_for_a_unique_table(case):
    """A clipped total must remain traceable to the same caption, page and version."""
    title = "Rail Traffic by Route" if case != "short" else "Traffic"
    table = f"# **{title} – National totals**\n\n|Route|Passengers|\n|---|---|\n|West|29|\n|All|56|"
    text = table + "\n\n" + (table if case == "duplicate" else "") + " " * 550
    db = OwnedParentReader(text)
    if case == "next_page":
        db.metadata["page_map"][0]["end_char"] = text.index("|All")
        db.metadata["page_map"][1]["start_char"] = text.index("|All")
    start = text.index("|Route")
    first = seed(text, start, text.index("\n|All"))
    name = title if case != "different" else "Rail Traffic by Region"
    hits, _ = await expand([first], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=case != "unbound", query=f"In the {name} table, what was the total?")
    if case == "unique":
        assert hits[0].content == table == text[hits[0].start_char:hits[0].end_char]
        assert hits[0].metadata["retrieval_method"] == "pdf_table_locator"
    else:
        assert "|All|56|" not in hits[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["joined", "quoted", "wrong", "duplicate", "unrelated", "other_page", "only_hit"])
async def test_referenced_note_is_local_unique_and_relevant(case):
    """An incidental number or a different page must never establish a note link."""
    head = "Late arrivals fell in the spring.<sup>6, 7</sup>"
    definition = "7 Sampling omitted overnight services."
    prefix = "> " if case == "quoted" else "6 Coverage changed. "
    body = prefix + (definition if case != "wrong" else "8 Sampling omitted overnight services.")
    text = head + "\n\nSchedules.\n\n" + body + "\n\n" + (definition if case == "duplicate" else "") + " " * 700
    db = OwnedParentReader(text)
    if case == "other_page":
        db.metadata["page_map"][0]["end_char"] = text.index(body)
        db.metadata["page_map"][1]["start_char"] = text.index(body)
    docs = [seed(text, 0, len(head)) for _ in range(1 if case == "only_hit" else 2)]
    hits, _ = await expand(docs, db, enable_parent_expansion=False, verify_locations=True, finish_pdf_sentences=True,
                           query="Report late arrivals" if case == "unrelated" else "Why did overnight arrivals fall?")
    assert hits[0].content == head and len(hits) == len(docs)
    if case in {"joined", "quoted"}:
        note = hits[1]
        assert note.content == definition == text[note.start_char:note.end_char]
        assert note.page_number == 1 and note.metadata["media_id"] == "1"
    else:
        assert all(hit.content == head for hit in hits)


@pytest.mark.asyncio
async def test_table_measure_above_units_is_citable_but_stays_within_its_page():
    intro = "Annual report.\n\n"
    subject = "### **Containers shipped overseas**\n\n"
    table = "(Thousands of units)\n\n#### Table 5. Monthly rate\n\n|Month|Large|\n|---|---|\n|April|13|"
    text = intro + subject + table + "\n" + " " * 450
    db = OwnedParentReader(text)
    first = seed(text, 0, len(intro))
    hits, _ = await expand([first], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query="What does Table 5 show?")
    assert hits[0].content == subject + table


@pytest.mark.asyncio
async def test_note_uses_redundant_slot_and_ignores_term_on_another_page():
    """Mentioning a similar issue elsewhere cannot stand in for the linked note."""
    main = "The ferry closed.<sup>8</sup>"
    note = "8 Overnight sailings were suspended."
    gap = " " * 100
    other = "Overnight freight schedule. Weekend rates."
    text = main + "\n\n" + note + "\n\n" + gap + other
    db = OwnedParentReader(text)
    docs = [
        seed(text, 0, len(main)),
        seed(text, text.index(other), text.index(" Weekend")),
        seed(text, 0, len(main)),
        seed(text, text.index("Weekend"), len(text)),
    ]
    hits, _ = await expand(docs, db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query="Explain overnight ferry services and weekend rates.")
    assert [hit.content for hit in hits] == [main, "Overnight freight schedule.", note, "Weekend rates."]


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [True, False])
async def test_note_competition_respects_reference_rank_not_physical_page_order(reverse):
    """A lower ranked page cannot veto the unique definition of a leading hit."""
    left = "Orchard survey.<sup>3</sup>"
    right = "Orchard deliveries.<sup>6</sup>"
    first = "3 Regional rates vary."
    second = "6 Winter loads travel by rail."
    text = (left + "\n\n" + first + "\n\n").ljust(95) + (right + "\n\n" + second + "\n\n").ljust(95)
    docs = [seed(text, 0, len(left)), seed(text, 95, 95 + len(right))]
    if reverse:
        docs.reverse()
    hits, _ = await expand([*docs, docs[0]], OwnedParentReader(text), enable_parent_expansion=False,
                           verify_locations=True, finish_pdf_sentences=True, query="Compare regional winter shipments")
    assert hits[-1].content == (second if reverse else first)


@pytest.mark.asyncio
@pytest.mark.parametrize("query, caption", [
    ("Give the total in Coastal Ferry Fares for visitors. Explain the notes.",
     "Coastal Ferry Fares – Visitors"),
    ("Use the data table for Figure 7 to compare fares.", "Data table for Figure 7. Prices"),
])
async def test_scoped_caption_keeps_final_rows_and_only_its_referenced_definitions(query, caption):
    """An adjacent display note must not detach a table from its verified caption."""
    rows = "|Port|Fares<sup>1, 2</sup>|\n|---|---|\n|East|11|\n|All|21|"
    table = f"### **{caption}**\n\n##### <u>[Rounded]</u>\n\n{rows}"
    wanted = table + "\n\n1 Includes transfers.\n\n2 Excludes tax."
    text = wanted + "\n\n3 Other conditions.\n\n### **Ports**\n\n" + rows + "\n\n1 No transfers." + " " * 550
    doc = seed(text, 0, text.index("\n"), chunk_type="heading")
    hits, _ = await expand([doc], OwnedParentReader(text), enable_parent_expansion=False,
                           verify_locations=True, finish_pdf_sentences=True, query=query)
    assert hits[0].content == wanted == text[hits[0].start_char:hits[0].end_char]


@pytest.mark.parametrize("case", ["ambiguous", "unrequested", "prefix", "page", "budget"])
def test_caption_locator_respects_caption_identity_page_and_note_budget(case):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_table

    table = "### Data table for Figure 7. Fares\n\n|Class|Fare<sup>1</sup>|\n|---|---|\n|West|39|"
    text = table + "\n\n1 Excludes tax.\n\n"
    if case == "ambiguous":
        text += table
    query = {"prefix": "Table for Figure 70", "unrequested": "Compare Figure 7 trends"}.get(
        case, "Use the table for Figure 7.")
    end = len(table) + 6 if case == "page" else len(text)
    limit = len(table) + 5 if case == "budget" else len(text)
    found = _named_table(query, text, [{"start_char": 0, "end_char": end}], limit)
    assert found == ((0, len(table)) if case in {"page", "budget"} else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["continue", "page", "section", "heading", "paragraph"])
async def test_vector_finishes_interrupted_conditional_across_soft_wrap_only(boundary):
    lead = "If all buses switch to electric"
    remainder = " power by early spring,\n\noperators will save 12 percent."
    if boundary == "heading":
        remainder = " power by early spring,\n\n## More options."
    if boundary == "paragraph":
        remainder = " power by early spring,\n\nOperators save 12 percent."
    text = lead + remainder + "\n\nOther topics." + " " * 240
    db = OwnedParentReader(text)
    cut = text.index("\n\n")
    if boundary == "page":
        db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = cut
    doc = seed(text, 0, len(lead), retrieval_method="vector", section_start=0,
               section_end=cut if boundary == "section" else len(text))
    hits, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query="Compare the projected savings.")
    assert hits[0].content == (lead + remainder if boundary == "continue" else lead)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["recover", "duplicate", "essential", "unrelated", "page"])
async def test_summary_uses_redundant_rank_for_unique_missing_section(mode):
    """Shared report vocabulary must not hide a requested second period."""
    omitted = "### Harbor traffic in spring\n\nHarbor traffic doubled in spring.\n\nTrips reached 44."
    current = "### Harbor traffic in autumn\n\nHarbor traffic slowed in autumn."
    text = omitted + "\n\n" + current + "\n\nAll-time peak in spring.\n\n"
    if mode == "duplicate":
        text += omitted + "\n\n"
    text += " " * 800
    db = OwnedParentReader(text)
    if mode == "page":
        db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = 44
    start = text.index("Harbor traffic slowed")
    end = text.index("\n\n", start)
    docs = [seed(text, start, end), seed(text, text.index("All-time"), text.index("All-time") + 24)]
    if mode != "essential":
        docs.insert(0, seed(text, start + 7, end))
    question = "Summarize harbor traffic in spring and autumn. Compare trips."
    if mode == "unrelated":
        question = "Summarize autumn traffic. Compare bridges."
    hits, _ = await expand(docs, db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query=question)
    assert (omitted in [hit.content for hit in hits]) == (mode == "recover")
    assert hits[-1].content == docs[-1].content
    assert len(hits) == len(docs)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["recover", "irrelevant", "table", "page", "new_heading", "oversize"])
async def test_compare_restores_matching_section_lead_when_only_the_last_measure_was_ranked(case):
    title = "### Autumn passenger traffic"
    intro = "Passenger traffic rose in autumn. Trips rose from 14 to 21."
    extra = {"table": "|area|trips|\n|---|---|\n|west|21|", "new_heading": "## Expenses",
             "oversize": "x" * 1800}.get(case, "")
    last = "Fares fell by 12 percent in autumn."
    section = "\n\n".join(s for s in (title, intro, extra, last) if s)
    text = "Background.\n\n" + section + "\n\n## Other\n\n" + " " * 2800
    start, end = text.index(title), text.index("\n\n## Other")
    db = OwnedParentReader(text)
    if case == "page":
        db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = text.index(last)
    doc = seed(text, text.index(last), end, chunk_type="text", section_start=start, section_end=end)
    question = "Compare autumn and spring passenger traffic, trips and fares."
    if case == "irrelevant":
        question = "Compare autumn and spring fare revenue."
    hits, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query=question)
    assert hits[0].content == (section if case == "recover" else last)
    assert hits[0].content == text[hits[0].start_char:hits[0].end_char]

@pytest.mark.asyncio
async def test_named_grouped_table_precedes_other_hits_in_shared_neighbor_budget():
    """Repeated date rows need their owning group even when other tables ranked first."""
    filler = "".join(f"|Local route {i} {'x' * 100}|23|\n" for i in range(35))
    table = "### Table 6. Intercity fares\n\n|Year|Fare|\n|---|---|\n" + "".join(
        f"|**District {i}**||\n" + "".join(f"|{year}|{year - 1990 + i}|\n" for year in range(1991, 2001))
        for i in range(17)
    ).rstrip()
    first_page = filler + "\n" + table + "\n"
    content = first_page + (" " * len(first_page))
    seeds = []
    for i in (7, 19, 28):
        pos = content.index(f"|Local route {i} ")
        seeds.append(seed(content, pos, content.index("\n", pos), chunk_type="table"))
    result, _ = await expand(seeds, OwnedParentReader(content), enable_parent_expansion=False,
                             verify_locations=True, finish_pdf_sentences=True, query="Use Table 6 for district 16.")
    assert len(result) == 3
    assert result[0].content == table == content[result[0].start_char:result[0].end_char]
    assert len(table) + sum(len(d.content) - len(s.content) for d, s in zip(result[1:], seeds)) <= 3200


@pytest.mark.parametrize("prefix", ["> 1", "> 1 ", "1 ", "> <sup>1</sup> "])
def test_table_locator_keeps_attached_definition_without_borrowing_the_next_note(prefix):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_table

    table = "# Table 5. Cycle times\n|Route|Minutes|\n|---|---|\n|North|<sup>1</sup>8.2|"
    wanted = table + "\n\n" + prefix + "Includes stops." + " Extra detail." * 45
    content = wanted + "\n\n> 2Another measure.\n"
    pages = [{"start_char": 0, "end_char": len(content)}]
    assert _named_table("Read Table 5", content, pages, 3200) == (0, len(wanted))
    assert _named_table("Read Table 5", content, pages, len(wanted) - 1) == (0, len(table))


@pytest.mark.parametrize("locator", ["caption", "row"])
def test_table_notes_bridge_local_keys_only_on_complete_matching_lines(locator):
    """Keep the exact stored span including intervening symbols, even with repeated page markers."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_table, _table_neighbors

    table = "# Table 8. Depot loads\n|Dock|Kg|\n|---|---|\n|Port<sup>2,4</sup>|24|"
    first = table + "\n\n(X) Withheld.\n\n2 Includes packaging."
    wanted = first + "\n> (Z) Less than half a unit.\n4 Dry weight."
    content = wanted + "\n\n## Table 9\n\n2 Different definition."
    pages = [{"start_char": 0, "end_char": len(content)}]
    if locator == "row":
        row = table.index("|Port")
        start, end = _table_neighbors(content, row, len(table), 0, len(content), pages, 800)
        assert content[start:end] == wanted[wanted.index("|Dock"):]
    else:
        assert _named_table("Explain Table 8.", content, pages, 800) == (0, len(wanted))
        assert _named_table("Explain Table 8.", content, pages, len(wanted) - 1) == (0, len(first))
        pages[0]["end_char"] = len(first)
        assert _named_table("Explain Table 8.", content, pages, 800) == (0, len(first))


@pytest.mark.parametrize("gap", ["Another measurement.", "# Legend", "|Next|Table|\n|---|---|", "5 Other note.",
                                 "(b) Another section", "(X) Hidden.\n" * 4, "(N) Unknown.\n\nOther text"])
def test_table_notes_do_not_cross_unrelated_material(gap):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_table

    table = "# Table 8\n|Dock|Kg|\n|---|---|\n|Port<sup>2</sup>|24|"
    content = table + "\n" + gap + "\n2 Wrong section."
    pages = [{"start_char": 0, "end_char": len(content)}]
    assert _named_table("Explain Table 8.", content, pages, 800) == (0, len(table))


@pytest.mark.parametrize("query", ["What do notes 2 and 3 mean in Table 12?", "Table 12, explain footnotes 2, 3."])
def test_requested_local_notes_can_follow_a_flattened_range_of_markers(query):
    """The question can name a local key even when a cell has lost its superscripts."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_table

    table = "## Table 12. Mileage\n|Zone|Range|\n|---|---|\n|West|2,345.2|\n|East<sup>4</sup>|9|"
    block = "\n> 1Minimum distance.\n> 2Includes rail.\n> 3Includes ferries.\n> 4Excludes air."
    text = table + block + "\n> 5Other unit."
    pages = [{"start_char": 0, "end_char": len(text)}]
    assert _named_table(query, text, pages, 1200) == (0, len(table + block))
    assert _named_table("Read Table 12.", text, pages, 1200) == (0, len(table))
    for barrier in ("## Another section", "Discussion follows.", "> 7Out of sequence.", "|Other|Units|"):
        broken = text.replace("> 2", barrier + "\n> 2")
        assert _named_table(query, broken, pages, 1200) == (0, len(table))


@pytest.mark.asyncio
@pytest.mark.parametrize(("slots", "tail_hit"), [(1, False), (2, False), (4, False), (2, True)])
async def test_long_named_table_keeps_caption_and_requested_endnotes_as_bounded_source_slices(slots, tail_hit):
    """Avoid truncating the head or inventing a joined passage across skipped rows."""
    caption = "### Table 16. Bridge traffic\n\n|Road|Vehicles<sup>5</sup>|\n|---|---|\n"
    rows = "".join(f"|Access road number {i}|{i * 11}|\n" for i in range(173))
    tail = "|All roads|164|\n\n(R) Revised.\n\n5 Excludes bicycles."
    before = "Approach roads.\n" * 12
    page = before + caption + rows + tail + "\n\n## Next section\n5 Other definition.\n"
    content = page.ljust(2 * len(page))
    seeds = [seed(content, i * 16, i * 16 + 15) for i in range(slots)]
    if tail_hit:
        seeds[-1] = seed(content, content.index("|Access road number 101|"), content.index(tail) + len(tail))
    hits, _ = await expand(seeds, OwnedParentReader(content), enable_parent_expansion=False,
                           verify_locations=True, finish_pdf_sentences=True,
                           query="Use Table 16 to compare traffic and explain note 5.")
    assert len(hits) == slots and hits[0].content.startswith(caption)
    located = [hit for hit in hits if hit.metadata.get("retrieval_method") == "pdf_table_locator"]
    assert all(content[hit.start_char:hit.end_char] == hit.content for hit in located)
    assert sum(len(hit.content) for hit in located) <= 3200
    assert all("Other definition" not in hit.content for hit in located)
    if slots > 1:
        assert hits[0].content.endswith("|") and hits[1].content.startswith("|")
        assert hits[1].content.endswith(tail) and hits[1].start_char > hits[0].end_char


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["recover", "other", "boundary", "nested", "long", "lookup"])
async def test_summary_restores_a_named_list_containing_a_ranked_bullet(case):
    """A hit on a middle item should retain the rest of the requested short list."""
    title = "## **Dispatch options**"
    prefix = "## Other\n\n" if case == "nested" else ""
    pad = "a" * 1900 if case == "long" else ""
    section = f"{title}\n\n{prefix}- Use a courier.\n\n- Send by rail.\n\n- Collect {pad}at the depot."
    text = "Before.\n\n" + section + "\n\n## Next\n\n- Do not include." + " " * 3000
    start = text.index("- Send")
    end = text.index("\n\n", start)
    db = OwnedParentReader(text)
    if case == "boundary":
        db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = end
    question = "Summarize the dispatch options in 80 words."
    if case == "other":
        question = "Summarize the finance options."
    if case == "lookup":
        question = "Which dispatch options mention rail?"
    doc = seed(text, start, end, chunk_type="list", section_start=text.index(title),
               section_end=text.index("## Next"))
    hits, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query=question)
    hit, = hits
    assert hit.content == (section if case == "recover" else text[start:end])
    assert text[hit.start_char:hit.end_char] == hit.content


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["recover", "page", "section", "unrelated", "heading", "table", "lookup"])
async def test_summary_reads_a_matching_followup_sentence_without_crossing_boundaries(case):
    lead = "The expedition reached the harbor."
    detail = "The expedition entered the harbor at 5 knots (Fig. 8)."
    if case == "unrelated":
        detail = "The ferry usually runs twice daily."
    if case == "heading":
        detail = "## Expedition harbor schedule."
    if case == "table":
        detail = "|Expedition|harbor|speed|."
    text = lead + "\n\n" + detail + " More details" * 150 + ".\n\n" + " " * 2800
    db = OwnedParentReader(text)
    if case == "page":
        db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = len(lead) + 22
    limit = len(lead) + 24 if case == "section" else len(text)
    doc = seed(text, 0, len(lead), chunk_type="text", section_start=0, section_end=limit)
    query = ("Locate" if case == "lookup" else "Summarize") + " the expedition's harbor arrival and speed."
    hits, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query=query)
    hit, = hits
    assert hit.content == (lead + "\n\n" + detail if case == "recover" else lead)
    assert text[hit.start_char:hit.end_char] == hit.content


@given(budget=st.integers(min_value=0, max_value=130))
def test_summary_expansion_spends_only_available_characters_on_a_complete_unit(budget):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _summary_neighbors

    text = "## Permit rules\n\n- Pay fees.\n\n- File forms.\n\nPermit rules require a receipt."
    pages = [{"start_char": 0, "end_char": len(text)}]
    start = text.index("- File")
    end = text.index("\n\nPermit")
    for kind in ("list", "text"):
        left, right = _summary_neighbors(text, start, end, 0, len(text), pages, kind,
                                         "Summarize permit rules", {"permit", "rules"}, budget)
        assert 0 <= left <= start < end <= right <= len(text)
        assert start - left + right - end <= budget
        assert left in (0, start) and right in (end, len(text))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["recover", "page", "section", "lookup", "different", "other", "too_far"])
async def test_summary_preserves_clipped_subgroup_and_requested_previous_label(mode):
    """Do not mistake an unlabeled subgroup value for the preceding total."""
    previous = "**All trips** together accounted for 420 bookings."
    if mode == "too_far":
        previous += " More detail." * 100
    current = "**Charter trips** accounted for 70 bookings."
    text = previous + "\n\n" + current + "\n\n" + " " * 2200
    left = text.index(current)
    start = text.index("trips", left)
    end = left + len(current)
    db = OwnedParentReader(text)
    if mode == "page":
        db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = left
    doc = seed(text, start, end, chunk_type="text", retrieval_method="vector",
               section_start=left if mode == "section" else 0, section_end=end)
    question = {"lookup": "Find all trips.", "different": "Summarize charter trips.",
                "other": "Summarize fares."}.get(mode, "Summarize all trips and fees.")
    hits, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query=question)
    expected = 0 if mode == "recover" else left
    assert hits[0].content == text[expected:end]
    assert (hits[0].start_char, hits[0].end_char) == (expected, end)
    assert hits[0].page_number == (2 if mode == "page" else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["page_tail", "mid_page", "other", "cut", "long", "heading", "table", "section"])
async def test_summary_recovers_a_requested_label_after_an_incomplete_paragraph(mode):
    """A named total can follow a hit ending midway through its previous paragraph."""
    lead = "The workshop repaired 31 chairs."
    rest = " Timings will be revised."
    if mode == "long":
        rest += " More detail." * 100
    if mode == "heading":
        rest += "\n## Other"
    if mode == "table":
        rest += "\n|group|cost|"
    total = "**All repairs** reached 210 items. That includes replacements."
    text = lead + rest + "\n\n" + total + "\n\n**Furniture repairs** reached 40 items."
    end = text.index(total) + len(total)
    db = OwnedParentReader(text)
    page_end = {"mid_page": end + 12, "cut": end - 4}.get(mode, end)
    db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = page_end
    query = "Summarize all parts." if mode == "other" else "Summarize all repairs."
    doc = seed(text, 0, len(lead), chunk_type="text", section_start=0,
               section_end=end - 4 if mode == "section" else len(text))
    hits, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query=query)
    expected = end if mode in ("page_tail", "mid_page") else len(lead)
    assert hits[0].content == text[:expected]
    assert (hits[0].start_char, hits[0].end_char) == (0, expected)


@pytest.mark.parametrize("mode", ["recover", "budget", "page", "unrelated"])
def test_summary_follows_relevant_sentence_to_next_named_total_within_one_budget(mode):
    """A retrieved paragraph, expanded sentence and requested label share one ceiling."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _summary_neighbors

    lead = "The workshop repaired 31 chairs."
    sentence = "A review changed the chair counts."
    rest = " The revision used receipts."
    total = "**All repairs** reached 210 items."
    text = lead + "\n\n" + sentence + rest + "\n\n" + total + "\n\nNext page."
    end = text.index(total) + len(total)
    ceiling = end - 1 if mode == "page" else end
    pages = [{"start_char": 0, "end_char": ceiling}]
    budget = end - len(lead) - int(mode == "budget")
    terms = {"permits"} if mode == "unrelated" else {"chair", "counts"}
    start, stop = _summary_neighbors(text, 0, len(lead), 0, len(text), pages, "text",
                                     "Summarize chair counts and all repairs.", terms, budget)
    expected = {"recover": end, "unrelated": len(lead)}.get(mode, text.index(rest))
    assert (start, stop) == (0, expected)


@pytest.mark.parametrize("case", ["matched", "short", "prefix", "duplicate", "different"])
def test_table_caption_can_introduce_a_question_without_the_word_table(case):
    """Require the complete multiword name and a real phrase boundary."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_table

    title = "Bus Costs" if case == "short" else "Annual Passenger Counts by Route"
    query_title = {"prefix": "Annual Passenger Counts", "different": title + " Variation"}.get(case, title)
    table = f"### **{title} – Coastal routes**\n\n#### <u>[Trips]</u>\n\n|City|April|\n|---|---|\n|Hill|47|"
    text = table + "\n\n" + (table if case == "duplicate" else "Notes.")
    found = _named_table(f"In {query_title}, compare totals.", text, [{"start_char": 0, "end_char": len(text)}], 3200)
    assert found == ((0, len(table)) if case == "matched" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["matched", "wrong", "duplicate", "partial", "columns", "slots", "no_marker"])
async def test_embedded_table_title_keeps_rows_units_and_verified_legend_separate(mode):
    """A first-cell caption must carry both identically named rows and cite its scale and key."""
    units = "(Data in tonnes unless otherwise specified)"
    marker = "" if mode == "no_marker" else "<sup>**e**</sup>"
    title = "Monthly Dispatches—West Coast"
    table = (f"|**{title}:**<br>|2021|2022{marker}|\n|---|---|---|\n|Rail:|||\n|Bulk|33|47|\n"
             "|Sea:|||\n|Bulk|54|29|")
    key = "eEstimated. — None."
    if mode == "columns":
        table = table.replace("|---|---|---|", "|Bad|Header|Shape|")
    intro = "# **Shipping**\n\n" + units + "\n\n" + "Cargo movement. " * 28 + "\n\n"
    one = intro + table + "\n\n## Overview\n\n"
    text = one + "Notes.\n\n" + key + ("\n\neEstimated independently." if mode == "duplicate" else "") + "\n"
    db = OwnedParentReader(text)
    db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = len(one)
    start = text.index("|**")
    count = 1 if mode == "slots" else 3
    docs = [seed(text, start, text.index("\n|Sea")) for _ in range(count)]
    name = {"wrong": "Monthly Dispatches for the East Coast", "partial": "Monthly Dispatches"}.get(
        mode, "Monthly Dispatches for the West Coast")
    hits, _ = await expand(docs, db, enable_parent_expansion=False, verify_locations=True,
                           finish_pdf_sentences=True, query=f"In {name}, compare bulk, units and estimate status.")
    assert len(hits) == count
    assert all(hit.content == text[hit.start_char:hit.end_char] for hit in hits)
    if mode in {"wrong", "partial", "columns"}:
        assert all("|Bulk|54|29|" not in hit.content for hit in hits)
    else:
        assert hits[0].content == table
        if count > 1:
            assert units in [hit.content for hit in hits]
            assert (key in [hit.content for hit in hits]) == (mode == "matched")
            if mode == "matched":
                assert hits[-1].page_number == 2


@pytest.mark.parametrize("mode", ["matched", "ambiguous", "short", "wrong", "clipped"])
def test_long_table_retrieves_requested_group_without_jumping_across_a_gap(mode):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _table_targets

    header = "## Table 13. Depot volumes\n|Item|June|July|\n|---|---|---|\n"
    group = "|**Parcel service**|||\n|Local|81|92|\n|Regional|53|65|"
    rows = "|Other region|124|997|\n" * 40
    text = header + rows + group + "\n|**Express service**|||\n" + rows + (group if mode == "ambiguous" else "")
    name = "cargo service" if mode == "wrong" else "parcel service"
    limit = text.index("|Regional|") if mode == "clipped" else len(text)
    targets = _table_targets(f"In Table 13 compare local and regional {name}.", text,
                             [{"start_char": 0, "end_char": limit}], 600, 1 if mode == "short" else 2)
    slices = [text[a:b] for a, b in targets]
    assert sum(map(len, slices)) <= 600
    assert slices[0].startswith(header)
    assert (group in slices) == (mode == "matched")


@pytest.mark.parametrize("mode", ["matched", "foreign_key", "duplicate", "too_far", "budget", "not_requested"])
def test_table_legend_requires_the_header_marker_and_unique_requested_meaning(mode):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _table_targets

    table = "# Table 6. Sales\n|Area|Feb<sup>x</sup>|\n|---|---|\n|Port|81|"
    middle = "\n\nNext page.\n\n"
    key = "x Provisional."
    if mode == "foreign_key":
        key = "p Provisional."
    text = table + middle + key + ("\n\nx Excluded." if mode == "duplicate" else "")
    last = len(table) + len(middle)
    pages = [{"start_char": 0, "end_char": len(table)}]
    if mode == "too_far":
        pages.append({"start_char": len(table), "end_char": last})
    pages.append({"start_char": last, "end_char": len(text)})
    budget = len(table) + len(key) - int(mode == "budget")
    query = "Read Table 6." if mode == "not_requested" else "Is the February value in Table 6 provisional?"
    targets = _table_targets(query, text, pages, budget, 3)
    expected = [table, key] if mode == "matched" else [table]
    assert [text[a:b] for a, b in targets] == expected


@given(budget=st.integers(min_value=75, max_value=1400), slots=st.integers(min_value=1, max_value=3))
def test_named_row_preserves_its_header_and_whole_cells_under_shared_budget(budget, slots):
    """A long flat table can supply an exact multiword row beyond the prefix."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _table_targets

    head = "# Table 3. Districts\n|District|Sales|\n|---|---|\n"
    table = head + "|Other district|56|\n" * 24 + "|Northern islands|35|\n|Southern islands|70|"
    query = "From Table 3, give sales for Northern islands."
    pages = [{"start_char": 0, "end_char": len(table)}]
    spans = _table_targets(query, table, pages, budget, slots)
    assert 0 < len(spans) <= slots
    assert sum(hi - lo for lo, hi in spans) <= budget
    assert all(table[lo:hi].endswith("|") for lo, hi in spans)
    assert all(lo >= spans[i - 1][1] for i, (lo, _) in enumerate(spans) if i)
    if slots > 1 and 200 <= budget < len(table):
        assert any("|Northern islands|35|" in table[lo:hi] for lo, hi in spans)
    assert table[slice(*spans[0])].startswith(head)

@pytest.mark.parametrize("mode", ["long_first", "short_first", "duplicate", "separate", "short_only"])
def test_nested_table_titles_disambiguate_by_query_span(mode):
    """A literal suffix of a longer named table is not a second request."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _table_targets

    suffix = "Station Maintenance Costs"
    full = "Coastal Railway " + suffix
    template = "## **{} – Budget**\n\n|Location|Quarter|\n|---|---|\n|Depot|{}|"
    short, long = template.format(suffix, 14), template.format(full, 87)
    text = "\n\n".join([short, long] if mode == "short_first" else [long, short])
    if mode == "duplicate":
        text += "\n\n" + template.format(full, 4)
    query = f"Use the {full} table for the depot."
    if mode == "separate":
        query += f" Also compare the {suffix} table."
    if mode == "short_only":
        query = f"From the {suffix} table, find the depot."
    spans = _table_targets(query, text, [{"start_char": 0, "end_char": len(text)}], 600, 2)
    expected = [] if mode in {"duplicate", "separate"} else [short if mode == "short_only" else long]
    assert [text[a:b] for a, b in spans] == expected

@pytest.mark.parametrize("request_text", ["Compare basic fares.", "Compare bookings.", "Compare basic fares and peak fares."])
def test_caption_words_do_not_count_as_group_requests(request_text):
    """A table named after several groups should not select groups just by its title."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _table_targets

    title = "Peak Fares and Basic Fares"
    head = f"## **{title} – Rail**\n\n|Station|2025|\n|---|---|\n|**Peak fares**||\n"
    last = "|**Basic fares**||\n|Meadow|39|"
    text = head + "|Other station|47|\n" * 42 + last
    query = f"From the {title} table, {request_text}"
    spans = _table_targets(query, text, [{"start_char": 0, "end_char": len(text)}], 400, 2)
    slices = [text[a:b] for a, b in spans]
    assert (last in slices) == (request_text == "Compare basic fares.")
    assert slices[0].startswith(head)
    assert sum(map(len, slices)) <= 400


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "vector", "lexical", "wrong_subject", "unrelated", "heading", "section", "page", "table", "oversized",
])
async def test_named_comparison_recovers_local_detail_beyond_clipped_history(case):
    """Recover a requested fact anchored to a named section without crossing another boundary."""
    lead = "## Mei Torres, Illustrator\n\nMei illustrated the field guide for the"
    history = " museum.\n\n**_Mei Torres_**\n\n**_www.example.org_**\n\n"
    detail = "In college, Mei studied pigments to improve image stability."
    if case == "wrong_subject":
        detail = detail.replace("Mei", "Kai")
    if case == "unrelated":
        detail = "Mei enjoys painting."
    if case == "heading":
        history += "## Other work\n\n"
    if case == "table":
        history += "|Date|Person|\n|---|---|\n"
    if case == "oversized":
        history += "x" * 1800 + "\n\n"
    text = lead + history + detail + "\n\nUnrelated sentence."
    db = OwnedParentReader(text)
    cut = len(lead + history) if case == "page" else len(text)
    db.metadata["page_map"] = [{"page_number": 1, "start_char": 0, "end_char": cut}]
    if case == "page":
        db.metadata["page_map"].append({"page_number": 2, "start_char": cut, "end_char": len(text)})
    doc = seed(text, 0, len(lead), retrieval_method="fts" if case == "lexical" else "vector",
               section_start=0, section_end=len(lead + history) if case == "section" else len(text), chunk_type="text")
    result, _ = await expand(
        [doc], db, enable_parent_expansion=False, verify_locations=True, finish_pdf_sentences=True,
        query="Compare Mei Torres and Tom Singh. Why did each study pigments?",
    )
    hit = result[0]
    assert (detail in hit.content) == (case in ("lexical", "vector"))
    assert hit.content == text[:hit.metadata["end_char"]]
    assert hit.metadata["page_spans"][0]["end_char"] == hit.end_char <= cut
    assert "Unrelated sentence" not in hit.content


@given(st.integers(0, 3200))
@settings(max_examples=25)
def test_named_comparison_detail_obeys_remaining_budget(budget):
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_comparison_end

    lead = "## Joana Muir\n\nThe display opened."
    tail = "\n\nJoana collected shells along the shore."
    text = lead + tail
    pages = [{"start_char": 0, "end_char": len(text)}]
    end = _named_comparison_end(text, 0, len(lead), len(text), pages, "Compare Joana Muir and Tom Li on shells.", budget)
    assert end == (len(text) if budget >= len(tail) else len(lead))


@pytest.mark.parametrize("query", ["Compare the two techniques for making buttons.",
                                   "How does Jules Ford make buttons?"])
def test_named_comparison_requires_a_requested_subject_and_comparison(query):
    """A common phrase or a simple lookup must not expand into a different subject."""
    from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import _named_comparison_end

    lead = "## Jules Ford and the two workshops\n\nHis work is exhibited."
    text = lead + "\n\nJules made the buttons."
    pages = [{"start_char": 0, "end_char": len(text)}]
    assert _named_comparison_end(text, 0, len(lead), len(text), pages, query, 800) == len(lead)


async def finish_vector_hit(text, hit, *, page_end=None, section_end=None,
                            question="What does the manual say?", **metadata):
    db = OwnedParentReader(text)
    if page_end is not None:
        db.metadata["page_map"][0]["end_char"] = db.metadata["page_map"][1]["start_char"] = page_end
    start = text.index(hit)
    doc = seed(text, start, start + len(hit), section_start=0, section_end=section_end or len(text),
               **{"retrieval_method": "vector", "chunk_type": "text", **metadata})
    result, _ = await expand([doc], db, enable_parent_expansion=False, verify_locations=True,
                             finish_pdf_sentences=True, query=question)
    assert result[0].content == text[result[0].start_char:result[0].end_char]
    return result[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize(("hit", "expected"), [
    # A cut after a comma hid the exception that follows it.
    ("Every crew reports to the dock manager, ",
     "Every crew reports to the dock manager, directly or by radio, unless the harbor board assigns another lead."),
    ("The harbor closed on March ", "The harbor closed on March 14, 2031, after a storm."),
    ("Visitors paid the U.S. ", "Visitors paid the U.S. Harbor Service in 2030."),
    ("board assigns another lead. The harbor closed on March 14, 2031, after a storm.",
     "Every crew reports to the dock manager, directly or by radio, unless the harbor board assigns another lead."
     " The harbor closed on March 14, 2031, after a storm."),
    ("Harbor Service in 2030.", "Visitors paid the U.S. Harbor Service in 2030."),
    ("The harbor closed on March 14, 2031, after a storm.", "The harbor closed on March 14, 2031, after a storm."),
])
async def test_vector_hit_finishes_the_sentence_cut_at_either_edge(hit, expected):
    text = ("Opening note.\n\nEvery crew reports to the dock manager, directly or by radio, unless the harbor board "
            "assigns another lead. The harbor closed on March 14, 2031, after a storm. Visitors paid the U.S. "
            "Harbor Service in 2030. A last remark.\n\nAnother topic." + " " * 400)
    assert await finish_vector_hit(text, hit) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("complete_edges", [True, False])
async def test_cut_sentences_are_finished_in_each_of_several_pdfs(complete_edges):
    class TwoPdfs(OwnedParentReader):
        texts = {1: "Crews report to the dock manager, unless the board objects. A last remark." + " " * 60,
                 2: "Visitors pay the harbor office, except on open days. Another remark." + " " * 60}

        def _use(self, media_id):
            super().__init__(self.texts[int(media_id)], id=int(media_id))

        def get_media_by_id(self, media_id, **kwargs):
            self._use(media_id)
            return self.parent

        def get_document_version(self, **kwargs):
            self._use(kwargs["media_id"])
            return {"content": self.content, "safe_metadata": self.metadata}

    hits = []
    for media_id, cut in ((1, "Crews report to the dock manager, "), (2, "Visitors pay the harbor office, ")):
        hit = seed(TwoPdfs.texts[media_id], 0, len(cut), media_id=str(media_id), retrieval_method="vector", chunk_type="text")
        hits.append(replace(hit, id=f"chunk-{media_id}"))
    result, _ = await expand(hits, TwoPdfs(TwoPdfs.texts[1]), enable_parent_expansion=False, verify_locations=True,
                             complete_edges=complete_edges, query="Compare the two harbor rules.")
    assert [doc.content for doc in result] == ([
        "Crews report to the dock manager, unless the board objects.",
        "Visitors pay the harbor office, except on open days.",
    ] if complete_edges else [hit.content for hit in hits])


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["page", "section", "long"])
async def test_vector_hit_keeps_its_edge_when_no_sentence_end_is_in_reach(limit):
    hit = "Every crew reports to the dock manager, "
    rest = "directly or by radio, " * (20 if limit == "long" else 1) + "unless the board objects."
    text = hit + rest + "\n\nAnother topic." + " " * 900
    cut = len(hit) + 8
    limits = {"page": {"page_end": cut}, "section": {"section_end": cut}}.get(limit, {})
    assert await finish_vector_hit(text, hit, **limits) == hit


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["cut_item", "lead_in", "lexical_lead_in", "lexical_item", "long", "page"])
async def test_hit_that_stops_inside_a_short_list_keeps_the_rest_of_it(case):
    lead = "Common warning signs are:"
    items = ["- Loss of access to charts, tides or radio", "- A slow winch", "   - Extra noise", "2. Repeated alarms"]
    if case == "long":
        items[2] = "- " + "extra noise " * 60
    listing = "\n\n".join([lead, *items])
    text = listing + "\n\n**Reference:** Harbor manual." + " " * 1500
    hit = lead if "lead_in" in case else items[1] if case == "lexical_item" else lead + "\n\n- Loss of access to charts, "
    options = {"retrieval_method": "fts"} if "lexical" in case else {}
    if case == "lexical_item":
        options["chunk_type"] = "list"
    if case == "page":
        options["page_end"] = text.index("\n\n   - Extra")
    expected = {
        "lexical_item": items[1],
        "long": "\n\n".join([lead, items[0]]),
        "page": "\n\n".join([lead, *items[:2]]),
    }.get(case, listing)
    assert await finish_vector_hit(text, hit, **options) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["the harbor office in the U.S.", "Harbor Office, 5 Dock Street, Unit 20429**"])
async def test_paragraph_without_an_ordinary_sentence_end_is_complete(ending):
    hit = "**Crews send their forms to "
    text = hit + ending + "\n\nAnother topic." + " " * 400
    assert await finish_vector_hit(text, hit) == hit + ending
