"""Contract between native subtitle export, player cue syntax and audiobook narration."""

import pytest

from tldw_Server_API.app.core.Audiobooks.audiobook_schemas import AlignmentPayload, AlignmentWord
from tldw_Server_API.app.core.Audiobooks.subtitle_generator import generate_subtitles
from tldw_Server_API.app.core.Audiobooks.subtitle_parser import normalize_subtitle_source

pytestmark = pytest.mark.unit


def subtitle(words, format, mode, **kwargs):
    """Give each alignment word a one-second cue."""
    alignment = AlignmentPayload(
        engine="kokoro",
        sample_rate=24000,
        words=[AlignmentWord(word=text, start_ms=i * 1000, end_ms=(i + 1) * 1000) for i, text in enumerate(words)],
    )
    return generate_subtitles(alignment, format=format, mode=mode, variant="wide", **kwargs)


@pytest.mark.parametrize("format", ["srt", "vtt", "ass"])
@pytest.mark.parametrize("mode", ["line", "highlight"])
def test_render_literal_narration_and_source_lines(format, mode):
    first = r"Read {x}, C:\Notes and <i>A&amp;B</i> -->"
    second = "NOTE the ending."
    source = first + "\n" + second
    output = subtitle([first + "\n", second], format, mode)
    assert normalize_subtitle_source(output, format) == source  # nosec B101
    if format == "ass":
        events = [line for line in output.splitlines() if line.startswith("Dialogue:")]
        assert [event.split(",")[1:3] for event in events] == [  # nosec B101
            ["0:00:00.00", "0:00:01.00"], ["0:00:01.00", "0:00:02.00"]
        ]
        assert output.count(r"{\k100}") == (2 if mode == "highlight" else 0)  # nosec B101
        assert r"\{{}x}" in output and "C:\\\u2060Notes" in output  # nosec B101
    else:
        blocks = output.split("\n\n")[1:] if format == "vtt" else output.split("\n\n")
        assert len(blocks) == 2 and all(block.count("-->") == 1 for block in blocks)  # nosec B101
        separator = "." if format == "vtt" else ","
        for i, block in enumerate(blocks):
            assert f"00:00:0{i}{separator}000 --> 00:00:0{i+1}{separator}000" in block  # nosec B101
        assert "&lt;i&gt;A&amp;amp;B&lt;/i&gt; --&gt;" in output  # nosec B101
        assert output.count("<c.hl>") == (2 if format == "vtt" and mode == "highlight" else 0)  # nosec B101


@pytest.mark.parametrize("format", ["srt", "vtt", "ass"])
def test_wrap_counts_visible_characters_before_encoding(format):
    output = subtitle(["A&B", "<x>", r"\N"], format, "word_count", words_per_cue=3, max_chars=7)
    assert normalize_subtitle_source(output, format) == "A&B <x>\n\\N"  # nosec B101
    if format == "ass":
        assert output.count(r"\N") == 1  # nosec B101


def test_control_blocks_and_identifiers_are_header_only():
    vtt = """\ufeffWEBVTT chapter notes

NOTE\tProduction comment
ignore me

STYLE
::cue { color: blue }

REGION
id:top

intro
00:00.000 --> 00:01.000 align:center
Notebook --> sideways
STYLE
REGION
WEBVTT is a word here.

00:01.000 --> 00:02.000
NOTE
Regionally important."""
    assert normalize_subtitle_source(vtt, "vtt") == (  # nosec B101
        "Notebook --> sideways\nSTYLE\nREGION\nWEBVTT is a word here.\nNOTE\nRegionally important."
    )


@pytest.mark.parametrize("format", ["srt", "vtt"])
def test_timing_shaped_dialogue_and_numeric_narration(format):
    stamp = "00:00:01.000 --> 00:00:02.000" if format == "vtt" else "00:00:01,000 --> 00:00:02,000"
    header = "WEBVTT\n\nid" if format == "vtt" else "\ufeff1"
    spoken_stamp = stamp.replace("-->", "--&gt;") if format == "vtt" else stamp
    text = f"{header}\n{stamp}\n1984\n{spoken_stamp}\nWalk A --> B."
    assert normalize_subtitle_source(text, format) == f"1984\n{stamp}\nWalk A --> B."  # nosec B101


def test_ass_comments_and_overrides_are_distinct_from_dialogue():
    fields = "0,0:00:00.00,0:00:01.00,Default,,0,0,0,,"
    text = f"[Events]\nComment: {fields}editor note\nDialogue: {fields}" + r"{\i1}Spoken, words{\i0}\NEnd"
    assert normalize_subtitle_source(text, "ass") == "Spoken, words\nEnd"  # nosec B101


def test_note_with_timing_like_content_remains_a_comment():
    text = "WEBVTT\n\nNOTE editor\n00:00.000 --> 00:01.000\nDraft\n\n00:01.000 --> 00:02.000\nFinal"
    assert normalize_subtitle_source(text, "vtt") == "Final"  # nosec B101


@pytest.mark.parametrize("format", ["srt", "vtt"])
def test_adjacent_cues_without_a_separator(format):
    if format == "vtt":
        text = "WEBVTT\n\n00:00.000 --> 00:01.000\nFirst\n00:01.000 --> 00:02.000\nSecond"
    else:
        text = "1\n00:00:00,000 --> 00:00:01,000\nFirst\n2\n00:00:01,000 --> 00:00:02,000\nSecond"
    assert normalize_subtitle_source(text, format) == "First\nSecond"  # nosec B101
