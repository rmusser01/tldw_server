import unicodedata

import pytest

from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.Chunking.exceptions import ChunkingError
from tldw_Server_API.app.core.Chunking.strategies.semantic import SemanticChunkingStrategy


def test_semantic_offsets_match_source_slices():
    strategy = SemanticChunkingStrategy()
    if not getattr(strategy, "_sklearn_available", False):
        pytest.skip("scikit-learn not available for semantic chunking")

    text = "Alpha one.\n\nBeta two?  Gamma three!"
    chunks = strategy.chunk_with_metadata(text, max_size=1, overlap=0, unit="characters")

    assert chunks, "Expected semantic chunking to return chunks"
    for chunk in chunks:
        start = chunk.metadata.start_char
        end = chunk.metadata.end_char
        assert text[start:end] == chunk.text


class _CharacterTokenizer:
    """Tokenize each source scalar independently, including whitespace."""

    @staticmethod
    def count_tokens(text):
        return len(text)


@pytest.fixture
def semantic_strategy(monkeypatch):
    strategy = SemanticChunkingStrategy()
    # Use the local span splitter to make punctuation/whitespace cases deterministic.
    monkeypatch.setattr(strategy, "_nltk_available", False)
    monkeypatch.setattr(strategy, "_get_tokenizer", lambda _name: _CharacterTokenizer())
    return strategy


def _assert_source_coverage(source, chunks):
    starts = [part.metadata.start_char for part in chunks]
    ends = [part.metadata.end_char for part in chunks]
    assert all(left < right for left, right in zip(starts, starts[1:]))  # nosec B101
    assert all(left < right for left, right in zip(ends, ends[1:]))  # nosec B101
    covered = set()
    for part in chunks:
        start, end = part.metadata.start_char, part.metadata.end_char
        assert source[start:end] == part.text and part.text.strip()  # nosec B101
        covered.update(range(start, end))
    assert all(index in covered for index, char in enumerate(source) if not char.isspace())  # nosec B101


@pytest.mark.parametrize("unit", ["words", "characters", "tokens"])
@pytest.mark.parametrize("source", ["One " + "long sentence " * 48 + "ends here.", "A. B. C. D. E. F."])
def test_semantic_secondary_split_enforces_bound(semantic_strategy, unit, source):
    chunks = semantic_strategy.chunk_with_metadata(source, max_size=5, overlap=0, unit=unit)

    assert len(chunks) > 1  # nosec B101
    _assert_source_coverage(source, chunks)
    for part in chunks:
        size = len(part.text.split()) if unit == "words" else len(part.text)
        assert size <= 5  # nosec B101
        if unit == "tokens":
            assert part.metadata.token_count == size  # nosec B101


def test_semantic_overlap_keeps_the_longest_fitting_sentence_suffix(semantic_strategy):
    source = "Oak shade. Oak branches. Oak. Oak grows here."
    options = {"max_size": 5, "overlap": 2, "unit": "words", "similarity_threshold": 0}
    chunks = semantic_strategy.chunk_with_metadata(source, **options)

    expected = ["Oak shade. Oak branches. Oak.", "Oak. Oak grows here."]
    assert [part.text for part in chunks] == expected  # nosec B101
    assert semantic_strategy.chunk(source, **options) == expected  # nosec B101
    assert list(semantic_strategy.chunk_generator(source, **options)) == expected  # nosec B101
    _assert_source_coverage(source, chunks)


@pytest.mark.parametrize("unit", ["characters", "tokens"])
def test_semantic_limit_counts_original_sentence_separators(semantic_strategy, unit):
    source = "Green oak.    Tall pine."
    chunks = semantic_strategy.chunk_with_metadata(source, max_size=20, unit=unit, similarity_threshold=0)

    assert [part.text for part in chunks] == ["Green oak.", "Tall pine."]  # nosec B101
    _assert_source_coverage(source, chunks)


def test_semantic_similarity_still_breaks_between_topics(semantic_strategy):
    source = "Marine tides rise. Marine tides fall. Forest oak grows. Forest oak leaf."
    chunks = semantic_strategy.chunk_with_metadata(source, max_size=30, min_chunk_size=2, unit="words")

    assert [part.text for part in chunks] == [  # nosec B101
        "Marine tides rise. Marine tides fall.",
        "Forest oak grows. Forest oak leaf.",
    ]
    _assert_source_coverage(source, chunks)


def test_semantic_character_split_keeps_fitting_graphemes_whole(semantic_strategy):
    source = "abe\u0301cd"
    chunks = semantic_strategy.chunk_with_metadata(source, max_size=3, unit="characters")

    assert len(chunks) > 1  # nosec B101
    for part in chunks:
        assert len(part.text) <= 3  # nosec B101
        assert not unicodedata.combining(part.text[0])  # nosec B101
    _assert_source_coverage(source, chunks)


def test_semantic_strict_split_keeps_a_fitting_joined_emoji_whole(semantic_strategy):
    source = "a👩\u200d💻z"
    chunks = semantic_strategy.chunk_with_metadata(
        source, max_size=3, unit="characters", strict_grapheme_end_expansion=True
    )

    assert [part.text for part in chunks] == ["a", "👩\u200d💻", "z"]  # nosec B101
    _assert_source_coverage(source, chunks)


def test_semantic_recounts_native_bpe_at_each_split(monkeypatch):
    tiktoken = pytest.importorskip("tiktoken")
    ranks = {bytes([byte]): byte for byte in range(256)}
    ranks.update({b"oa": 256, b"oak": 257, b" oak": 258})
    encoding = tiktoken.Encoding(name="semantic", pat_str="(?s).+", mergeable_ranks=ranks, special_tokens={})
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: encoding)
    strategy = SemanticChunkingStrategy()
    source = "oak oak oak oak oak oak"

    chunks = strategy.chunk_with_metadata(source, max_size=2, unit="tokens")

    assert len(chunks) > 1  # nosec B101
    for part in chunks:
        assert part.metadata.token_count == len(encoding.encode(part.text)) <= 2  # nosec B101
    _assert_source_coverage(source, chunks)


def test_semantic_facade_keeps_the_same_bounded_source_chunks():
    source = "A paragraph without internal punctuation and with a long list of ordinary words."
    chunker = Chunker()
    options = {"method": "semantic", "unit": "words", "max_size": 4, "overlap": 0}
    chunks = chunker.chunk_text_with_metadata(source, **options)

    assert all(part.metadata.word_count <= 4 for part in chunks)  # nosec B101
    assert chunker.chunk_text(source, **options) == [part.text for part in chunks]  # nosec B101
    assert list(chunker.chunk_text_generator(source, **options)) == [part.text for part in chunks]  # nosec B101
    _assert_source_coverage(source, chunks)


def test_semantic_rejects_a_token_bound_smaller_than_a_single_scalar(semantic_strategy, monkeypatch):
    tokenizer = _CharacterTokenizer()
    monkeypatch.setattr(tokenizer, "count_tokens", lambda text: 2 * len(text))
    monkeypatch.setattr(semantic_strategy, "_get_tokenizer", lambda _name: tokenizer)

    with pytest.raises(ChunkingError, match="max_size"):
        semantic_strategy.chunk("Oversized", max_size=1, unit="tokens")
