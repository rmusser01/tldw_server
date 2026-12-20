"""Contract and allocation regressions for normalized MCP media retrieval."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import media_module as media

pytestmark = pytest.mark.unit


def reader(text, chunks=None):
    module = media.MediaModule(ModuleConfig(name="media"))

    def read_range(mid, left, right):
        return [
            {"chunk_index": index, "chunk_text": body, "uuid": f"u{index}"}
            for index, body in chunks.items()
            if left <= index <= right
        ]

    module.db = SimpleNamespace(
        get_media_by_id=lambda *a, **kw: {"id": 1, "content": text, "owner_user_id": 42},
        has_unvectorized_chunks=lambda _: bool(chunks),
        get_unvectorized_chunks_in_range=Mock(side_effect=read_range),
    )
    return module


def get(module, loc, **options):
    return module._media_get_normalized_sync(
        1,
        {
            "mode": "chunk_with_siblings",
            "chars_per_token": 1,  # nosec B105 - token length estimate
            "chunk_size_tokens": 2,
            "loc": loc,
            **options,
        },
        SimpleNamespace(user_id=42, metadata={}),
    )


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize(
    ("anchor", "options", "expected"),
    [
        (2, {"sibling_window": 0}, "cc"),
        (2, {"sibling_window": 0, "max_tokens": 30}, "cc"),
        (2, {"sibling_window": 1, "max_tokens": 30}, "bb\n\ncc\n\ndd"),
        (2, {"max_tokens": 4}, "bb\n\ncc"),
        (2, {"max_tokens": 1}, "cc"),
        (0, {"max_tokens": 7}, "aa\n\nbb\n\ncc"),
        (4, {"sibling_window": 2}, "cc\n\ndd\n\ne"),
        (3, {"max_tokens": 3}, "dd\n\ne"),
    ],
)
def test_stored_and_fallback_window_parity(stored, anchor, options, expected):
    chunks = dict(enumerate(["aa", "bb", "cc", "dd", "e"])) if stored else None
    result = get(reader("aabbccdde", chunks), {"chunk_index": anchor}, **options)
    assert result["content"] == expected  # nosec B101
    assert result["meta"]["loc"]["chunk_index"] == anchor  # nosec B101


def test_sparse_window_skips_gaps_but_budget_stops_at_missing_neighbors():
    module = reader("", {0: "A", 2: "C", 3: "D", 5: "F"})
    loc = {"chunk_index": 2}
    assert get(module, loc, sibling_window=3)["content"] == "A\n\nC\n\nD\n\nF"  # nosec B101
    assert get(module, loc, max_tokens=10)["content"] == "C\n\nD"  # nosec B101


def test_budget_expands_in_blocks_without_retrying_oversize_neighbor():
    module = reader("", {0: "x" * 500, **dict.fromkeys(range(1, 201), "q")})
    result = get(module, {"chunk_index": 1}, max_tokens=150)
    assert result["content"] == "\n\n".join(["q"] * 150)  # nosec B101
    ranges = [call.args[1:] for call in module.db.get_unvectorized_chunks_in_range.call_args_list]
    assert len(ranges) <= 4  # nosec B101
    assert all(right - left <= 128 for left, right in ranges)  # nosec B101
    assert sum(left == 0 for left, _ in ranges) == 1  # nosec B101


@pytest.mark.parametrize(
    "loc,index,body",
    [
        ({"chunk_index": -9}, 0, "aa"),
        ({"chunk_index": 999}, 2, "c"),
        ({"approx_offset": -1}, 0, "aa"),
        ({"approx_offset": 2}, 1, "bb"),
        ({"approx_offset": 999}, 2, "c"),
    ],
)
def test_unindexed_anchor_bounds(loc, index, body):
    result = get(reader("aabbc"), loc, mode="chunk")
    assert result["content"] == body  # nosec B101
    assert result["meta"]["loc"] == {"chunk_index": index, "approx_offset": 2 * index}  # nosec B101


def test_empty_fallback_has_no_locator():
    result = get(reader(""), {"chunk_index": 12})
    assert (result["content"], result["meta"]["loc"]) == ("", None)  # nosec B101


def test_ten_mib_document_slices_only_requested_chunk_and_bounded_snippet():
    class CountingText(str):
        copied = 0

        def __getitem__(self, key):
            result = super().__getitem__(key)
            if isinstance(key, slice):
                self.copied += len(result)
            return result

        def split(self, *args, **kwargs):
            self.copied += len(self)
            return super().split(*args, **kwargs)

    text = CountingText("abc def " * (10 * 1024 * 1024 // 8))
    result = get(reader(text), {"approx_offset": 6_000_001}, mode="chunk", chunk_size_tokens=2000)
    assert result["content"] == "abc def " * 250  # nosec B101
    assert result["meta"]["loc"] == {"chunk_index": 3000, "approx_offset": 6_000_000}  # nosec B101
    assert text.copied <= 2300  # nosec B101


@pytest.mark.parametrize("text", ["a" * 5000, "  x\t a  \n b  ", "a" * 49 + "   b", " \t" * 5000 + "one\u2003two"])
def test_bounded_snippet_preserves_whitespace_normalization(text):
    assert reader(text)._make_snippet(text, None, 50) == " ".join(text.split())[:50]  # nosec B101


def test_batch_failure_retains_offsets_and_legacy_reader_needs_no_existence_probe(monkeypatch):
    hits = [{"id": "3", "content": "x find"}, {"id": 4, "content": "find"}, {"id": 5, "content": "other"}]
    monkeypatch.setattr(media, "search_media", lambda *a, **kw: (hits, len(hits)))
    module = reader("")
    batch = Mock(side_effect=DatabaseError("temporary"))
    module.db.get_unvectorized_anchor_indices_for_offsets = batch
    results = module._media_search_normalized_sync("find")["results"]
    assert [row["loc"] for row in results] == [{"approx_offset": 2}, {"approx_offset": 0}, None]  # nosec B101
    batch.assert_called_once()
    del module.db.get_unvectorized_anchor_indices_for_offsets
    legacy = Mock(side_effect=[0, DatabaseError("missing")])
    module.db.get_unvectorized_anchor_index_for_offset = legacy
    results = module._media_search_normalized_sync("find")["results"]
    assert [row["loc"] for row in results] == [{"chunk_index": 0}, {"approx_offset": 0}, None]  # nosec B101
    assert legacy.call_count == 2  # nosec B101


@given(
    lengths=st.lists(st.integers(0, 50), min_size=1, max_size=30),
    position=st.integers(0, 30),
    radius=st.integers(0, 30),
    budget=st.integers(1, 100),
    cpt=st.integers(1, 5),
)
def test_bounds_match_greedy_left_first_expansion(lengths, position, radius, budget, cpt):
    """Check the optimized selection against a simple reference that retries blocked sides."""
    anchor = min(position, len(lengths) - 1)
    costs = [max(1, (size + cpt - 1) // cpt) for size in lengths]
    chosen = [anchor]
    remaining = budget - costs[anchor]
    while True:
        before = len(chosen)
        for index in (min(chosen) - 1, max(chosen) + 1):
            if 0 <= index < len(lengths) and abs(index - anchor) <= radius and costs[index] <= remaining:
                chosen.append(index)
                remaining -= costs[index]
        if len(chosen) == before:
            break
    bounds = media.MediaModule._chunk_window_bounds(anchor, radius, budget, cpt, dict(enumerate(lengths)).get)
    assert bounds == (min(chosen), max(chosen))  # nosec B101
