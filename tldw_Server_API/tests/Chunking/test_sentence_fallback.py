"""Exercise sentence fallback and source offsets through the public Chunker."""

import sys
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chunking import Chunker
from tldw_Server_API.app.core.Chunking.strategies.sentences import SentenceChunkingStrategy


def _unavailable(*args, **kwargs):
    raise ValueError("optional sentence data unavailable")


def _pysbd(segment):
    return SimpleNamespace(Segmenter=lambda **kwargs: SimpleNamespace(segment=segment))


def _assert_public_sentences(source, expected, language):
    chunker = Chunker()
    options = {"method": "sentences", "max_size": 1, "overlap": 0, "language": language}
    assert chunker.chunk_text(source, **options) == expected
    assert list(chunker.chunk_text_generator(source, **options)) == expected
    records = chunker.chunk_text_with_metadata(source, **options)
    previous_end = 0
    assert [record.text for record in records] == expected
    for record in records:
        start = source.index(record.text, previous_end)
        end = start + len(record.text)
        assert (record.metadata.start_char, record.metadata.end_char) == (start, end)
        assert not source[previous_end:start].strip()
        previous_end = end
    assert not source[previous_end:].strip()


@pytest.mark.parametrize(
    "module",
    [
        None,
        SimpleNamespace(Segmenter=_unavailable),
        _pysbd(_unavailable),
        _pysbd(lambda text: []),
        _pysbd(lambda text: ["  "]),
        _pysbd(lambda text: ["Again."]),
        _pysbd(lambda text: ["Again.", "fabricated"]),
        _pysbd(lambda text: ["Again.", None]),
        _pysbd(lambda text: text),
    ],
    ids=["absent", "constructor-error", "segment-error", "empty", "whitespace", "partial", "unmatched", "null", "str"],
)
def test_unusable_optional_output_keeps_repeated_sentences_and_offsets(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "pysbd", module)
    source = "  Again.\tAgain.\n\u2003No punctuation | here  "
    _assert_public_sentences(source, ["Again.", "Again.", "No punctuation | here"], "en")


def test_working_segmenter_keeps_abbreviation_and_repeated_offsets(monkeypatch):
    expected = ["Dr. Lee left.", "Again.", "Again."]
    monkeypatch.setitem(sys.modules, "pysbd", _pysbd(lambda text: expected))
    _assert_public_sentences("  Dr. Lee left.\tAgain.\nAgain. ", expected, "en")


@pytest.mark.parametrize("combine_short", [False, True])
def test_native_tokenizer_padding_preserves_source_and_normalized_views(monkeypatch, combine_short):
    segments = ["Dr. Lee left.\t  ", "Again.\n", "Again."]
    source = "".join(segments)
    monkeypatch.setitem(sys.modules, "pysbd", _pysbd(lambda text: segments))
    chunker = Chunker()
    options = {
        "method": "sentences",
        "max_size": 3,
        "overlap": 0,
        "combine_short": combine_short,
        "min_sentence_length": 99,
    }
    expected = ["Dr. Lee left. Again. Again."]
    assert chunker.chunk_text(source, **options) == expected
    assert list(chunker.chunk_text_generator(source, **options)) == expected
    assert [r.text for r in chunker.chunk_text_with_metadata(source, align_text_to_source=False, **options)] == expected
    (aligned,) = chunker.chunk_text_with_metadata(source, **options)
    assert (aligned.text, aligned.metadata.start_char, aligned.metadata.end_char) == (source, 0, len(source))


@pytest.mark.parametrize(
    ("language", "source", "expected"),
    [
        ("en", "  a|b | c.  d|e", ["a|b | c.", "d|e"]),
        ("en", "   unpunctuated tail  ", ["unpunctuated tail"]),
        ("en", "?!  Really?!  Yes...  !", ["?!", "Really?!", "Yes...", "!"]),
        ("en", "...", ["..."]),
        ("hi", " एक|एक।  आखिरी", ["एक|", "एक।", "आखिरी"]),
        ("ja", "猫｜犬。猫|犬！？", ["猫｜犬。", "猫|犬！？"]),
    ],
)
def test_fallback_uses_only_configured_marks_and_keeps_punctuation(monkeypatch, language, source, expected):
    monkeypatch.setitem(sys.modules, "pysbd", None)
    _assert_public_sentences(source, expected, language)


@pytest.mark.parametrize(
    "tokenize",
    [None, _unavailable, lambda text: [], lambda text: ["คำแรก"]],
    ids=["absent", "error", "empty", "partial"],
)
def test_thai_fallback_uses_thai_marks_even_with_english_pysbd(monkeypatch, tokenize):
    module = SimpleNamespace(sent_tokenize=tokenize) if tokenize else None
    monkeypatch.setitem(sys.modules, "pythainlp.tokenize", module)
    monkeypatch.setitem(sys.modules, "pysbd", _pysbd(lambda text: [text.strip()]))
    _assert_public_sentences(" คำแรก มีช่อง…คำท้ายฯ  คำ|สุดท้าย ", ["คำแรก มีช่อง…", "คำท้ายฯ", "คำ|สุดท้าย"], "th")


def test_working_thai_tokenizer_can_split_without_punctuation(monkeypatch):
    expected = ["คำแรก", "คำซ้ำ", "คำซ้ำ"]
    monkeypatch.setitem(sys.modules, "pythainlp.tokenize", SimpleNamespace(sent_tokenize=lambda text: expected))
    monkeypatch.setitem(sys.modules, "pysbd", _pysbd(lambda text: [text]))
    _assert_public_sentences("คำแรกคำซ้ำคำซ้ำ", expected, "th")


def test_unreadable_thai_tokenizer_data_falls_back_on_init_and_language_change(monkeypatch):
    class UnreadableThaiData:
        @property
        def sent_tokenize(self):
            raise PermissionError("local dictionary is unreadable")

    monkeypatch.setitem(sys.modules, "pythainlp.tokenize", UnreadableThaiData())
    source, expected = "หนึ่ง…สองฯ", ["หนึ่ง…", "สองฯ"]
    _assert_public_sentences(source, expected, "th")
    assert SentenceChunkingStrategy("th").chunk(source, 1) == expected


def test_overlapping_windows_keep_source_and_normalized_rendering(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysbd", _pysbd(_unavailable))
    chunker = Chunker()
    source = "  Again.\tAgain.\n Tail "
    options = {"method": "sentences", "max_size": 2, "overlap": 1, "language": "en"}
    normalized = ["Again. Again.", "Again. Tail", "Tail"]
    assert chunker.chunk_text(source, **options) == normalized
    assert list(chunker.chunk_text_generator(source, **options)) == normalized
    records = chunker.chunk_text_with_metadata(source, **options)
    offsets = [(2, 15), (9, 21), (17, 21)]
    assert [(r.metadata.start_char, r.metadata.end_char) for r in records] == offsets
    assert [r.text for r in records] == [source[start:end] for start, end in offsets]
    unaligned = chunker.chunk_text_with_metadata(source, align_text_to_source=False, **options)
    assert [r.text for r in unaligned] == normalized


@given(st.text(alphabet="aअคำ語!?。।|… \t\n", max_size=100), st.sampled_from(["en", "th", "hi", "ja"]))
@settings(max_examples=60)
def test_regex_spans_cover_all_non_whitespace_in_order(source, language):
    # This property tests regex spans, not optional tokenizer initialization.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "pysbd", None)
        patch.setitem(sys.modules, "pythainlp.tokenize", None)
        strategy = SentenceChunkingStrategy(language)
    records = strategy.chunk_with_metadata(source, max_size=1)
    end = 0
    for record in records:
        start = record.metadata.start_char
        assert end <= start < record.metadata.end_char
        assert not source[end:start].strip()
        end = record.metadata.end_char
        assert source[start:end] == record.text
    assert not source[end:].strip()
