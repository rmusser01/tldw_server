import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Video.playlist_preflight import (
    classify_playlist_url,
    extract_playlist_preflight,
    normalize_preflight_items,
    resolve_duplicate_policy_action,
)


pytestmark = pytest.mark.unit


def test_youtube_watch_list_url_detects_playlist_context():
    parsed = classify_playlist_url("https://www.youtube.com/watch?v=PrNmmN6qBiw&list=PL0065D9B288E6804B")

    assert parsed.source_kind == "youtube_watch_playlist"
    assert parsed.playlist_id == "PL0065D9B288E6804B"
    assert parsed.video_id == "PrNmmN6qBiw"
    assert parsed.is_playlist is True


def test_preflight_duplicate_in_batch_uses_normalized_source_id():
    items = normalize_preflight_items(
        [
            {"source_url": "https://youtu.be/abc123", "title": "A"},
            {"source_url": "https://www.youtube.com/watch?v=abc123", "title": "A duplicate"},
        ]
    )

    assert [item.duplicate_status for item in items] == [
        "new",
        "duplicate_in_batch",
    ]
    assert items[1].duplicate_of_ordinal == 1


def test_generic_entry_id_is_not_assumed_to_be_youtube_video():
    items = normalize_preflight_items(
        [
            {
                "id": "generic-entry-123",
                "url": "generic-entry-123",
                "title": "Conference archive page",
            }
        ]
    )

    assert items[0].source_url == "generic-entry-123"
    assert items[0].normalized_source_id == "url:generic-entry-123"


def test_preflight_item_without_source_is_not_selected():
    items = normalize_preflight_items(
        [
            {
                "ordinal": 1,
                "title": "Private unavailable talk",
            }
        ]
    )

    assert items[0].source_url == ""
    assert items[0].duplicate_status == "unknown"
    assert items[0].selected is False


def test_extract_playlist_preflight_rejects_single_video_url():
    class FakeYoutubeDL:
        def __init__(self, _opts):
            pass

        def __enter__(self):
            raise AssertionError("single-video URLs should fail before yt-dlp extraction")

        def __exit__(self, *_args):
            return False

    with pytest.raises(ValueError, match="not_playlist_url"):
        extract_playlist_preflight(
            "https://www.youtube.com/watch?v=abc123",
            youtube_dl_cls=FakeYoutubeDL,
        )


def test_extract_playlist_preflight_uses_metadata_only_ytdlp_options():
    calls = []

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            calls.append(("enter", self.opts))
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, url, *, download):
            calls.append(("extract", url, download))
            return {
                "id": "PLtest",
                "title": "Conference 2010",
                "webpage_url": "https://www.youtube.com/playlist?list=PLtest",
                "entries": [
                    {
                        "id": "abc123",
                        "url": "abc123",
                        "title": "Opening Keynote",
                        "duration": 120,
                        "channel": "Conference Org",
                    },
                    {
                        "id": "def456",
                        "webpage_url": "https://www.youtube.com/watch?v=def456",
                        "title": "Systems Talk",
                        "duration": 240,
                    },
                ],
            }

    result = extract_playlist_preflight(
        "https://www.youtube.com/playlist?list=PLtest",
        max_items=10,
        youtube_dl_cls=FakeYoutubeDL,
    )

    assert result.playlist_id == "PLtest"
    assert result.playlist_title == "Conference 2010"
    assert result.item_count == 2
    assert [item.source_url for item in result.items] == [
        "https://www.youtube.com/watch?v=abc123",
        "https://www.youtube.com/watch?v=def456",
    ]
    assert calls[0][1]["skip_download"] is True
    assert calls[0][1]["extract_flat"] is True
    assert calls[1] == (
        "extract",
        "https://www.youtube.com/playlist?list=PLtest",
        False,
    )


def test_extract_playlist_preflight_truncates_large_playlist():
    class FakeYoutubeDL:
        def __init__(self, _opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, *, download):
            assert download is False
            return {
                "id": "PLtest",
                "title": "Conference 2010",
                "entries": [
                    {"id": "abc123", "url": "abc123", "title": "Opening"},
                    {"id": "def456", "url": "def456", "title": "Systems"},
                    {"id": "ghi789", "url": "ghi789", "title": "Closing"},
                ],
            }

    result = extract_playlist_preflight(
        "https://www.youtube.com/playlist?list=PLtest",
        max_items=2,
        youtube_dl_cls=FakeYoutubeDL,
    )

    assert result.item_count == 2
    assert result.selected_count == 2
    assert result.warnings == ["Playlist truncated to 2 items."]


def test_extract_playlist_preflight_warns_and_deselects_entry_without_source():
    class FakeYoutubeDL:
        def __init__(self, _opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, *, download):
            assert download is False
            return {
                "id": "PLtest",
                "title": "Conference 2010",
                "entries": [
                    {"title": "Private unavailable talk"},
                ],
            }

    result = extract_playlist_preflight(
        "https://www.youtube.com/playlist?list=PLtest",
        max_items=10,
        youtube_dl_cls=FakeYoutubeDL,
    )

    assert result.item_count == 1
    assert result.selected_count == 0
    assert result.duplicate_count == 1
    assert result.warnings == ["Playlist entry 1 has no source URL."]
    assert result.items[0].duplicate_status == "unknown"
    assert result.items[0].selected is False


@pytest.mark.parametrize(
    ("policy", "expected_status", "expected_submit"),
    [
        ("skip", "skipped_existing", False),
        ("overwrite", "planned", True),
        ("update_metadata_only", "skipped_existing", False),
        ("include_existing", "skipped_existing", False),
    ],
)
def test_duplicate_policy_action_for_existing_duplicate(policy, expected_status, expected_submit):
    action = resolve_duplicate_policy_action(
        duplicate_status="duplicate_existing",
        policy=policy,
    )

    assert action.planned_status == expected_status
    assert action.should_submit_job is expected_submit


def test_duplicate_policy_action_does_not_skip_new_items():
    action = resolve_duplicate_policy_action(
        duplicate_status="new",
        policy="skip",
    )

    assert action.planned_status == "planned"
    assert action.should_submit_job is True


def test_duplicate_policy_action_does_not_skip_unknown_items():
    action = resolve_duplicate_policy_action(
        duplicate_status="unknown",
        policy="skip",
    )

    assert action.planned_status == "planned"
    assert action.should_submit_job is True


@pytest.mark.parametrize("max_items", [1, 100, 500])
def test_yt_dlp_receives_a_bounded_metadata_range(max_items):
    """Exercise yt-dlp's actual range selection with a synthetic playlist, without network I/O."""
    from yt_dlp import YoutubeDL

    consumed = []

    def entries():
        for index in range(max_items + 20):
            consumed.append(index)
            yield {
                "_type": "url",
                "id": str(index),
                "url": f"https://www.youtube.com/watch?v={index}",
                "ie_key": "Youtube",
            }

    class OfflineYoutubeDL(YoutubeDL):
        def __init__(self, options):
            super().__init__(options, auto_init=False)

        def extract_info(self, url, *, download):
            assert download is False
            assert self.params["extract_flat"] is True
            assert self.params["skip_download"] is True
            return self.process_ie_result(
                {
                    "_type": "playlist",
                    "extractor": "synthetic",
                    "extractor_key": "Synthetic",
                    "id": "PLtest",
                    "title": "Synthetic playlist",
                    "webpage_url": url,
                    "entries": entries(),
                },
                download=download,
            )

    result = extract_playlist_preflight(
        "https://www.youtube.com/playlist?list=PLtest",
        max_items=max_items,
        youtube_dl_cls=OfflineYoutubeDL,
    )

    assert consumed == list(range(max_items + 1))
    assert result.item_count == max_items
    assert result.warnings == [f"Playlist truncated to {max_items} items."]


@pytest.mark.parametrize("extra", [0, 1, 5000])
def test_lazy_playlist_stops_after_one_probe_inside_extractor_context(extra):
    """The local cap still applies when the supplied extractor ignores playlist_items."""
    options = {}
    consumed = []
    entries = [
        {"id": "abc", "title": "First"},
        {"title": "Unavailable"},
        {"url": "https://youtu.be/abc", "title": "Repeat"},
    ]

    class LazyPlaylist:
        def __init__(self, opts):
            options.update(opts)

        def __enter__(self):
            self.active = True
            return self

        def __exit__(self, *_args):
            self.active = False

        def extract_info(self, url, *, download):
            assert download is False
            return {"entries": self.items()}

        def items(self):
            for index in range(len(entries) + extra):
                assert self.active
                if index > len(entries):
                    pytest.fail("Read past the truncation probe")
                consumed.append(index)
                yield entries[index] if index < len(entries) else {"id": "probe"}

    result = extract_playlist_preflight(
        "https://www.youtube.com/watch?v=abc&list=PLtest",
        max_items=3,
        youtube_dl_cls=LazyPlaylist,
    )

    assert options["playlist_items"] == "1:4"
    assert options["lazy_playlist"] is True
    assert consumed == list(range(4 if extra else 3))
    assert [(item.ordinal, item.title, item.duplicate_status, item.selected) for item in result.items] == [
        (1, "First", "new", True),
        (2, "Unavailable", "unknown", False),
        (3, "Repeat", "duplicate_in_batch", False),
    ]
    assert result.items[2].duplicate_of_ordinal == 1
    assert (result.item_count, result.selected_count, result.duplicate_count) == (3, 1, 2)
    expected = ["Playlist truncated to 3 items."] if extra else []
    assert result.warnings == [*expected, "Playlist entry 2 has no source URL."]


def test_non_dictionary_entries_cannot_trigger_unbounded_scanning():
    """Invalid placeholders consume raw positions, but only dictionaries get ordinals."""

    class SparseEntries:
        def __bool__(self):
            pytest.fail("Testing truthiness may fully resolve a lazy playlist")

        def __iter__(self):
            yield None
            yield {"id": "first"}
            yield {"id": "second"}
            pytest.fail("Read past three raw positions")

    class SparsePlaylist:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, *, download):
            return {"entries": SparseEntries()}

    result = extract_playlist_preflight(
        "https://www.youtube.com/playlist?list=PLtest",
        max_items=2,
        youtube_dl_cls=SparsePlaylist,
    )

    assert [(item.ordinal, item.normalized_source_id) for item in result.items] == [
        (1, "youtube:video:first"),
        (2, "youtube:video:second"),
    ]
    assert result.warnings == []


@pytest.mark.parametrize("limit", [0, -2, 501])
def test_invalid_playlist_range_is_rejected_before_extractor_start(limit):
    class UnexpectedExtractor:
        def __init__(self, _options):
            pytest.fail("Invalid ranges must not reach yt-dlp")

    with pytest.raises(ValueError, match="invalid_max_items"):
        extract_playlist_preflight(
            "https://www.youtube.com/playlist?list=PLtest",
            max_items=limit,
            youtube_dl_cls=UnexpectedExtractor,
        )
