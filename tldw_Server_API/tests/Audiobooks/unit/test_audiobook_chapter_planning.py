"""Regression coverage for shared chapter detection and per-source marker lookup."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints.audio import audiobooks
from tldw_Server_API.app.core.Audiobooks.audiobook_schemas import ChapterPreview
from tldw_Server_API.app.core.Audiobooks.tag_parser import TimestampMarker, parse_tagged_text
from tldw_Server_API.app.services import audiobook_jobs_worker as worker

pytestmark = pytest.mark.unit


def test_preview_and_worker_import_the_same_chapter_detector():
    assert audiobooks._detect_chapters is worker._detect_chapters


@pytest.mark.parametrize(
    ("text", "options", "expected"),
    [
        (" \n", {}, []),
        ("No headings.", {}, [(None, 0, 12, 2)]),
        (
            "Chapter 1\nOne.\nChapter 2\nTwo.",
            {},
            [("Chapter 1", 0, 14, 3), ("Chapter 2", 15, 29, 3)],
        ),
        (
            "Kapitel 1\nA.\nKapitel 2\nB.",
            {"language": "de"},
            [("Kapitel 1", 0, 12, 3), ("Kapitel 2", 13, 25, 3)],
        ),
        (
            "Act A\nAlpha.\nAct B\nBeta.",
            {"custom_pattern": r"^Act [AB]"},
            [("Act A", 0, 12, 3), ("Act B", 13, 24, 3)],
        ),
    ],
)
def test_preview_and_worker_project_chapter_metadata(text, options, expected):
    for detect in (audiobooks._detect_chapters, worker._detect_chapters):
        previews = detect(text, **options)
        assert [(p.title, p.start_offset, p.end_offset, p.word_count) for p in previews] == expected
        assert [p.chapter_id for p in previews] == [f"ch_{i:03d}" for i in range(1, len(expected) + 1)]


def test_reordered_and_repeated_chapters_keep_marker_order_and_overrides():
    tags = parse_tagged_text(
        "[[chapter:id=first]]\nA.\n[[voice=early]]\n[[speed=1.05]]\nMore.\n"
        "[[chapter:id=second]]\n[[voice=one]]\n[[voice=two]]\n[[speed=1.1]]\n[[speed=1.2]]\n"
        "[[ts=00:00:01.000]]\n[[ts=00:00:02.000]]\nB.\n[[ts=00:00:03.000]]\nC.\n"
        "[[chapter:id=third]]\n[[ts=00:00:04.000]]\nD.\n[[ts=00:00:05.000]]\n"
    )
    # Deliberately unordered marker collections retain their original tie and timestamp order.
    tags.voice_markers.append(tags.voice_markers.pop(0))
    tags.speed_markers.append(tags.speed_markers.pop(0))
    tags.ts_markers.reverse()
    specs = [
        {"chapter_id": "third"},
        {"chapter_id": "second", "voice": "request", "speed": 1.8},
        {"chapter_id": "first"},
        {"chapter_id": "second"},
    ]
    profile = worker.VoiceProfileConfig("profile", "default", 0.9, {"first": {"voice": "first voice"}})
    plan = worker._build_chapter_plan(tags.clean_text, specs, tag_result=tags, voice_profile=profile)

    assert [(p.chapter_id, p.voice, p.speed) for p in plan] == [
        ("third", "two", 1.2),
        ("second", "request", 1.8),
        ("first", "first voice", 0.9),
        ("second", "two", 1.2),
    ]
    assert [[(a.offset, a.time_ms) for a in p.alignment_anchors] for p in plan] == [
        [(0, 4000)],
        [(3, 3000), (0, 2000), (0, 1000)],
        [],
        [(3, 3000), (0, 2000), (0, 1000)],
    ]


def test_many_chapters_read_source_markers_once_then_use_indexed_lookups(monkeypatch):
    size = 128
    tags = parse_tagged_text(
        "".join(
            f"[[chapter:id=c{i}]]\n[[voice=v{i}]]\n[[speed=1.1]]\n[[ts=00:00:01.000]]\nWord.\n" for i in range(size)
        )
    )
    order = list(range(size - 1, -1, -2)) + list(range(0, size, 2)) + [size - 1]
    selections = [{"chapter_id": f"c{i}"} for i in order]
    reads = {}

    def observe_offsets(markers):
        cls = type(markers[0])
        reads[cls] = 0

        def read_offset(marker):
            reads[cls] += 1
            return vars(marker)["offset"]

        monkeypatch.setattr(cls, "offset", property(read_offset), raising=False)
        return cls

    marker_types = [observe_offsets(markers) for markers in (tags.voice_markers, tags.speed_markers, tags.ts_markers)]
    plan = worker._build_chapter_plan(tags.clean_text, selections, tag_result=tags)

    assert [(p.voice, p.speed, [(a.offset, a.time_ms) for a in p.alignment_anchors]) for p in plan] == [
        (f"v{i}", 1.1, [(0, 1000)]) for i in order
    ]
    # Allow a full pass for setup, logarithmic lookups, and one returned timestamp per selection.
    bound = 2 * size + len(order) * (2 * size.bit_length() + 1)
    assert all(reads[cls] <= bound for cls in marker_types), reads


@given(st.lists(st.integers(min_value=0, max_value=12), max_size=40))
def test_each_chapter_gets_its_original_timestamp_subsequence(offsets):
    # Detected headings can have whitespace gaps or end offsets expanded to a grapheme boundary.
    chapters = [
        ChapterPreview(chapter_id=str(i), start_offset=start, end_offset=end, word_count=1)
        for i, (start, end) in enumerate([(1, 4), (3, 6), (8, 11)])
    ]
    markers = [TimestampMarker(offset=offset, time_ms=i) for i, offset in enumerate(offsets)]
    by_chapter = worker._index_chapter_timestamps(chapters, markers)
    for chapter in chapters:
        assert by_chapter.get(chapter.chapter_id, []) == [
            m for m in markers if chapter.start_offset <= m.offset < chapter.end_offset
        ]
