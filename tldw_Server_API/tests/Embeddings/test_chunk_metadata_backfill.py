import pytest

from tldw_Server_API.app.core.Embeddings.chunk_metadata_backfill import normalize_chunk_metadata


@pytest.mark.unit
def test_normalize_chunk_type_from_alias():
    updated, changed = normalize_chunk_metadata({"chunk_type": "header"})
    assert changed is True
    assert updated["chunk_type"] == "heading"


@pytest.mark.unit
def test_normalize_chunk_type_from_paragraph_kind():
    updated, changed = normalize_chunk_metadata({"paragraph_kind": "code_fence"})
    assert changed is True
    assert updated["chunk_type"] == "code"


@pytest.mark.unit
def test_fill_offsets_from_indices():
    updated, changed = normalize_chunk_metadata({"start_index": "10", "end_offset": 42})
    assert changed is True
    assert updated["start_char"] == 10
    assert updated["end_char"] == 42


@pytest.mark.unit
def test_skip_default_chunk_type_when_disabled():
    updated, changed = normalize_chunk_metadata({"foo": "bar"}, default_chunk_type=None)
    assert changed is False
    assert "chunk_type" not in updated


@pytest.mark.unit
def test_default_chunk_type_when_requested():
    updated, changed = normalize_chunk_metadata({}, default_chunk_type="text")
    assert changed is True
    assert updated["chunk_type"] == "text"


@pytest.mark.unit
@pytest.mark.parametrize("side", ["start", "end"])
@pytest.mark.parametrize(
    ("index", "offset", "short", "expected"),
    [
        (0, 8, 12, 0),
        (None, 0, 12, 0),
        (None, None, 0, 0),
        ("12", 8, 4, 12),
        ("invalid", False, " 0 ", 0),
        (True, "3", 9, 3),
        (float("inf"), float("nan"), 4, 4),
        (False, True, "invalid", None),
    ],
)
def test_first_valid_offset_alias(side, index, offset, short, expected):
    source = {f"{side}_index": index, f"{side}_offset": offset, side: short}
    updated, changed = normalize_chunk_metadata(source)
    if expected is None:
        assert updated == source and not changed
    else:
        assert updated == {**source, f"{side}_char": expected} and changed
        assert type(updated[f"{side}_char"]) is int


@pytest.mark.unit
def test_backfill_keeps_present_canonical_coordinates_and_honors_disabled_offsets():
    canonical = {"start_char": 0, "end_char": 15, "start_index": 5, "end_index": 8}
    assert normalize_chunk_metadata(canonical) == (canonical, False)
    raw = {"start_index": 0, "end_index": 7}
    assert normalize_chunk_metadata(raw, fill_offsets=False) == (raw, False)
