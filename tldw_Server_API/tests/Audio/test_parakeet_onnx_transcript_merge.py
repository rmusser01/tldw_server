"""Parakeet overlap transcription preserves the text contract with bounded prefix work."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_ONNX as onnx


def reference_merge(fragments: list[str]) -> str:
    """Apply the original whitespace and longest-boundary-match rules directly."""
    if not fragments:
        return ""
    text = fragments[0]
    for fragment in fragments[1:]:
        if not fragment:
            continue
        left, right = text.split(), fragment.split()
        for size in range(min(len(left), len(right), 5), 0, -1):
            if left[-size:] == right[:size]:
                text = " ".join(left + right[size:])
                break
        else:
            text += " " + fragment
    return text


@pytest.mark.unit
@given(st.lists(st.text(alphabet=" abAB,!?\t\n\u00a0", max_size=24), max_size=24))
def test_overlap_preserves_text_contract(fragments):
    assert onnx.merge_with_overlap_removal(fragments) == reference_merge(fragments)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fragments", "expected"),
    [
        (["", "  A", "", "\t", " b  "], "   A \t  b  "),
        (["  A  b ", "c!  ", "c! D", " e\tF "], "A b c! D  e\tF "),
        (["a b c d e f", "a b c d e f g"], "a b c d e f a b c d e f g"),
        (["A,  B", "b x", "B x"], "A,  B b x B x"),
        (["a b a b", "a b a b c"], "a b a b c"),
        ([" X Y", "Y", ""], "X Y"),
    ],
)
def test_overlap_and_disjoint_boundaries(fragments, expected):
    assert onnx.merge_with_overlap_removal(fragments) == expected


@pytest.mark.unit
@pytest.mark.parametrize("count", [32, 128, 512])
def test_split_work_scales_with_input_text(count):
    words = [f"word{i:04}" for i in range(7 * count + 1)]
    fragments = [" ".join(words[start:start + 8]) for start in range(0, 7 * count, 7)]
    split_chars = 0

    def measure_split(frame, event, fn):
        nonlocal split_chars
        if (frame.f_code is onnx.merge_with_overlap_removal.__code__
                and event == "c_call" and fn.__name__ == "split" and isinstance(fn.__self__, str)):
            split_chars += len(fn.__self__)

    previous = sys.getprofile()
    try:
        sys.setprofile(measure_split)
        result = onnx.merge_with_overlap_removal(fragments)
    finally:
        sys.setprofile(previous)
    assert result == " ".join(words)
    assert split_chars <= 2 * sum(map(len, fragments))


@pytest.mark.unit
def test_chunked_onnx_returns_merged_transcript(monkeypatch):
    segments = iter([" Hello\t world", "world  again", "  Done!"])
    tokenizer = SimpleNamespace(decode=lambda _tokens: next(segments))
    field = SimpleNamespace(name="waveforms", shape=[1, None])
    session = SimpleNamespace(
        get_inputs=lambda: [field],
        get_outputs=lambda: [SimpleNamespace(name="ids")],
        run=lambda *_args: [np.array([[1]])],
    )
    monkeypatch.setattr(onnx, "get_mel_features", lambda *_args: np.ones((2, 2), dtype=np.float32))
    text = onnx.transcribe_chunked_onnx(
        np.ones(12, dtype=np.float32), 2, session, tokenizer, 3, 1, "overlap",
    )
    assert text == "Hello world again   Done!"
