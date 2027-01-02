"""Tests for video intake budgets without contacting external extractors."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Files as audio
from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import Video_DL_Ingestion_Lib as video
from tldw_Server_API.app.core.Ingestion_Media_Processing.yt_dlp_limits import DownloadBudget
from tldw_Server_API.tests.MediaIngestion_NEW.unit.test_video_ingestion import _process_with_confabulation

pytestmark = pytest.mark.unit

PLAYLIST = "https://www.youtube.com/playlist?list="
WATCH = "https://www.youtube.com/watch?v="


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(video, "_raise_if_url_blocked", lambda url: None)
    monkeypatch.setattr(audio, "_validate_outbound_url", lambda url: None)
    monkeypatch.setattr(video, "warn_if_yt_dlp_is_stale", lambda: None)
    monkeypatch.setattr(video, "MAX_VIDEO_INPUTS", 3, raising=False)
    monkeypatch.setattr(video, "DEFAULT_MAX_VIDEO_FILE_SIZE_BYTES", 10)
    monkeypatch.setattr(audio, "MAX_FILE_SIZE", 10)


class Stub:
    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def playlists(monkeypatch, groups):
    consumed = []
    options = []

    class Extractor(Stub):
        def extract_info(self, url, download):
            options.append(self.opts)

            def entries():
                for item in groups[url.split("=")[-1]]:
                    consumed.append(item)
                    yield {"id": item, "url": WATCH + item}

            return {"title": "Example", "entries": entries()}

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    return consumed, options


def test_playlist_overflow_stops_before_first_item(monkeypatch, tmp_path):
    consumed, options = playlists(monkeypatch, {"a": "12", "b": "3456789"})
    process = Mock()
    monkeypatch.setattr(video, "process_single_video", process)
    with pytest.raises(ValueError, match="limit.*3"):
        _process_with_confabulation(tmp_path, [PLAYLIST + "a", PLAYLIST + "b"])
    assert consumed == list("1234")
    assert [option["playlist_items"] for option in options] == ["1:3", "1:2"]
    assert all(option["lazy_playlist"] for option in options)
    process.assert_not_called()


def test_shared_limit_includes_local_files_and_direct_inputs(monkeypatch):
    consumed, _ = playlists(monkeypatch, {"a": "12345"})
    with pytest.raises(ValueError, match="limit.*3"):
        video.parse_and_expand_urls(["clip.mp4", WATCH + "d", PLAYLIST + "a"])
    assert consumed == ["1", "2"]


def test_playlist_order_and_first_occurrence(monkeypatch):
    playlists(monkeypatch, {"a": "12", "b": "2"})
    assert video.parse_and_expand_urls([PLAYLIST + "a", PLAYLIST + "b"]) == [WATCH + "1", WATCH + "2"]
    assert video.parse_and_expand_urls([WATCH + "x"]) == [WATCH + "x"]


def transfer(monkeypatch, events, size=5):
    completed = []

    class Extractor(Stub):
        def extract_info(self, url, download):
            if not download:
                return {"title": "Audio", "id": "1"}
            return {"filepath": str(self.download([url]))}

        def download(self, urls):
            root = Path(self.opts["outtmpl"]).parent
            for stream, total in events:
                destination = root / stream
                part = destination.with_suffix(".part")
                part.write_bytes(b"x" * total)
                for hook in self.opts.get("progress_hooks", []):
                    hook(
                        {
                            "status": "downloading",
                            "filename": str(destination),
                            "tmpfilename": str(part),
                            "downloaded_bytes": total,
                        }
                    )
            completed.append(self.opts)
            if "%(title)" in self.opts["outtmpl"]:
                output = root / "output.mp4"
            else:
                output = Path(self.opts["outtmpl"].replace("%(ext)s", "mp3"))
            output.write_bytes(b"x" * size)
            return output

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    return completed


@pytest.mark.parametrize("info", [None, {"filesize": 1}])
@pytest.mark.parametrize(
    "events", [[("video", 11)], [("video", 5), ("video", 7), ("audio", 4)], [("seg1", 6), ("seg2", 6)]]
)
def test_transfer_is_aborted_before_postprocessing(monkeypatch, tmp_path, info, events):
    keep = tmp_path / "unrelated.part"
    keep.write_bytes(b"mine")
    completed = transfer(monkeypatch, events)
    with pytest.raises(ValueError, match="exceed"):
        video.download_video(WATCH + "1", tmp_path, info, True)
    assert not completed
    assert list(tmp_path.iterdir()) == [keep]
    assert keep.read_bytes() == b"mine"


def test_valid_selected_transfer_ignores_other_formats(monkeypatch, tmp_path):
    completed = transfer(monkeypatch, [("video", 3), ("video", 7), ("audio", 3)], size=10)
    path = video.download_video(WATCH + "1", tmp_path, {"formats": [{"filesize": 1000}]}, True)
    assert Path(path).stat().st_size == 10
    assert completed[0]["max_filesize"] == 10


def test_selected_stream_declarations_are_combined(monkeypatch, tmp_path):
    completed = transfer(monkeypatch, [])
    info = {"requested_formats": [{"filesize": 7}, {"filesize": 4}]}
    with pytest.raises(ValueError, match="exceed"):
        video.download_video(WATCH + "1", tmp_path, info, True)
    assert not completed


def test_oversize_merged_output_is_rejected(monkeypatch, tmp_path):
    transfer(monkeypatch, [("video", 6), ("audio", 4)], size=11)
    with pytest.raises(ValueError, match="exceed"):
        video.download_video(WATCH + "1", tmp_path, {}, True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("events, size", [([("audio", 11)], 5), ([("audio", 6)], 11)])
def test_youtube_audio_checks_transfer_and_output(monkeypatch, tmp_path, events, size):
    completed = transfer(monkeypatch, events, size)
    path, error = audio.download_youtube_audio(WATCH + "1", output_dir=tmp_path)
    assert path is None and "exceed" in error
    assert bool(completed) == (size > 10)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("persist", [False, True])
async def test_api_rejects_oversize_playlist_and_releases_slot(monkeypatch, persist):
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.media.process_videos import process_videos_endpoint
    from tldw_Server_API.app.api.v1.schemas.media_request_models import ProcessVideosForm
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence

    consumed, _ = playlists(monkeypatch, {"a": "123456789"})
    slot = Mock(release=AsyncMock())
    monkeypatch.setattr(persistence.concurrency_quota, "acquire_slot", AsyncMock(return_value=slot))
    admitted = AsyncMock()
    form = ProcessVideosForm(urls=[PLAYLIST + "a"], perform_analysis=False, perform_chunking=False)
    common = {
        "background_tasks": Mock(),
        "form_data": form,
        "files": None,
        "db": Mock(client_id="acct"),
        "current_user": Mock(id=123),
        "usage_log": Mock(),
    }
    with pytest.raises(HTTPException) as err:
        if persist:
            await persistence.add_media_orchestrate(admit_after_duplicate_check=admitted, **common)
        else:
            await process_videos_endpoint(request=Mock(), injected_response=Mock(), **common)
    assert err.value.status_code == 413
    assert "limit of 3" in err.value.detail and "No items processed" in err.value.detail
    assert consumed == list("1234")
    if persist:
        slot.release.assert_awaited_once()
        admitted.assert_awaited_once()


def test_duplicate_youtube_id_is_deduplicated_across_playlist_entries(monkeypatch):
    class Extractor(Stub):
        def extract_info(self, url, download):
            return {
                "entries": [{"url": WATCH + "abc&index=1", "id": "abc"}, {"url": WATCH + "abc&index=2", "id": "abc"}]
            }

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    assert video.parse_and_expand_urls([PLAYLIST + "a"]) == [WATCH + "abc&index=1"]


def test_merge_hook_catches_omitted_progress(monkeypatch, tmp_path):
    class Extractor(Stub):
        def extract_info(self, url, download):
            root = Path(self.opts["outtmpl"]).parent
            files = [root / "a", root / "v"]
            for path in files:
                path.write_bytes(b"123456")
            event = {"status": "started", "info_dict": {"__files_to_merge": files}}
            for hook in self.opts.get("postprocessor_hooks", []):
                hook(event)
            pytest.fail("over-budget merge started")

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    with pytest.raises(ValueError, match="exceeds"):
        video.download_video(WATCH + "1", tmp_path, None, True)


def test_transfer_hook_uses_staged_bytes_when_counter_is_low(monkeypatch, tmp_path):
    class Extractor(Stub):
        def extract_info(self, url, download):
            root = Path(self.opts["outtmpl"]).parent
            part = root / "audio.part"
            part.write_bytes(b"x" * 11)
            event = {"status": "downloading", "tmpfilename": str(part), "downloaded_bytes": 1}
            for hook in self.opts.get("progress_hooks", []):
                hook(event)
            pytest.fail("oversized staging file survived")

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    with pytest.raises(ValueError, match="exceeds"):
        video.download_video(WATCH + "1", tmp_path, {}, False)


def test_renamed_transfer_is_checked_before_postprocessing(monkeypatch, tmp_path):
    class Extractor(Stub):
        def extract_info(self, url, download):
            root = Path(self.opts["outtmpl"]).parent
            path = root / "video.mp4"
            path.write_bytes(b"x" * 11)
            event = {"status": "finished", "filename": str(path), "tmpfilename": str(path) + ".part"}
            for hook in self.opts.get("progress_hooks", []):
                hook(event)
            pytest.fail("oversized file survived a rename")

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    with pytest.raises(ValueError, match="exceeds"):
        video.download_video(WATCH + "1", tmp_path, {}, True)


def test_resumed_progress_is_counted_once(monkeypatch, tmp_path):
    completed = transfer(monkeypatch, [("video", 6), ("video", 3), ("video", 7), ("audio", 3)], size=10)
    output = video.download_video(WATCH + "1", tmp_path, None, True)
    assert Path(output).stat().st_size == 10
    assert completed[0]["continuedl"] is True


def test_metadata_probe_does_not_expand_a_playlist(monkeypatch):
    seen = []

    class Extractor(Stub):
        def extract_info(self, url, download):
            seen.append(self.opts)
            return {"title": "example"}

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    for probe in (video.get_video_info, video.extract_video_info, video.extract_metadata):
        probe(WATCH + "1")
    assert all(opts["noplaylist"] and opts["playlist_items"] == "1" for opts in seen)


def test_postprocess_ignores_stale_merge_inputs_during_move_files(tmp_path):
    budget = DownloadBudget(limit=10)
    a = tmp_path / "a.f137.mp4"
    v = tmp_path / "v.f140.m4a"
    merged = tmp_path / "final.mp4"
    a.write_bytes(b"12345")
    v.write_bytes(b"67890")
    info = {"__files_to_merge": [str(a), str(v)], "filepath": str(merged)}
    budget._postprocess({"status": "started", "postprocessor": "Merger", "info_dict": info})
    a.unlink()
    v.unlink()
    merged.write_bytes(b"1234567890")
    budget._postprocess({"status": "finished", "postprocessor": "Merger", "info_dict": info})
    # MoveFilesAfterDownloadPP fires with stale __files_to_merge after Merger deleted inputs.
    budget._postprocess({"status": "started", "postprocessor": "MoveFiles", "info_dict": info})
    budget._postprocess({"status": "finished", "postprocessor": "MoveFiles", "info_dict": info})


@pytest.mark.asyncio
async def test_api_maps_yt_dlp_download_error_during_playlist_discovery_to_502(monkeypatch):
    from unittest.mock import AsyncMock

    from fastapi import HTTPException
    from yt_dlp.utils import DownloadError

    from tldw_Server_API.app.api.v1.schemas.media_request_models import ProcessVideosForm
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence

    class FailingExtractor(Stub):
        def extract_info(self, url, download):
            raise DownloadError("upstream playlist unavailable")

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", FailingExtractor)
    slot = Mock(release=AsyncMock())
    monkeypatch.setattr(persistence.concurrency_quota, "acquire_slot", AsyncMock(return_value=slot))
    form = ProcessVideosForm(urls=[PLAYLIST + "a"], perform_analysis=False, perform_chunking=False)
    with pytest.raises(HTTPException) as err:
        await persistence.add_media_orchestrate(
            background_tasks=Mock(),
            form_data=form,
            files=None,
            db=Mock(client_id="acct"),
            current_user=Mock(id=123),
            usage_log=Mock(),
        )
    assert err.value.status_code == 502
    assert err.value.detail == "Playlist discovery failed."
    slot.release.assert_awaited_once()


def test_playlist_keeps_path_based_videos_without_expanding_nested_playlists(monkeypatch):
    class Extractor(Stub):
        def extract_info(self, url, download):
            return {
                "entries": [
                    {"url": "https://www.youtube.com/shorts/alpha?list=a"},
                    {"url": PLAYLIST + "nested"},
                    {"url": "https://www.youtube.com/live/beta?list=a"},
                ]
            }

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", Extractor)
    assert video.parse_and_expand_urls([PLAYLIST + "a"]) == [WATCH + "alpha", WATCH + "beta"]


def test_part_only_progress_and_finished_filename_count_once(tmp_path):
    budget = DownloadBudget(limit=10)
    part = tmp_path / "video.mp4.part"
    part.write_bytes(b"1234567")
    budget._progress({"status": "downloading", "tmpfilename": str(part)})
    finished = part.rename(tmp_path / "video.mp4")
    budget._progress({"status": "finished", "filename": str(finished)})
    budget._progress({"status": "downloading", "filename": "audio", "downloaded_bytes": 3})
    with pytest.raises(ValueError, match="exceeds"):
        budget._progress({"status": "downloading", "filename": "audio", "downloaded_bytes": 4})


def test_split_parts_with_the_same_parent_format_count_separately(tmp_path):
    budget = DownloadBudget(limit=10)
    event = {"status": "downloading", "info_dict": {"format_id": "137+140"}, "downloaded_bytes": 6}
    budget._progress({**event, "tmpfilename": str(tmp_path / "video.mp4.part")})
    with pytest.raises(ValueError, match="exceeds"):
        budget._progress({**event, "tmpfilename": str(tmp_path / "audio.m4a.part")})


def test_finished_callback_checks_final_file_even_if_stale_part_remains(tmp_path):
    budget = DownloadBudget(limit=10)
    part = tmp_path / "video.mp4.part"
    part.write_bytes(b"x")
    final = tmp_path / "video.mp4"
    final.write_bytes(b"x" * 11)
    with pytest.raises(ValueError, match="exceeds"):
        budget._progress({"status": "finished", "tmpfilename": str(part), "filename": str(final)})


def test_playlist_handles_none_info_and_skips_unusable_playlist_entries(monkeypatch):
    class NoneExtractor(Stub):
        def extract_info(self, url, download):
            return None

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", NoneExtractor)
    assert video.parse_and_expand_urls([PLAYLIST + "a"]) == []

    class MixedExtractor(Stub):
        def extract_info(self, url, download):
            return {
                "entries": [
                    {"url": "//www.youtube.com/shorts/abc?list=a"},
                    {"url": "https://www.youtube.com/watch?v=%20&list=a"},
                    {"url": "https://www.youtube.com/watch?v=good1&list=a"},
                ]
            }

    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", MixedExtractor)
    assert video.parse_and_expand_urls([PLAYLIST + "a"]) == [WATCH + "good1"]


@pytest.mark.asyncio
async def test_upload_only_video_batch_over_limit_fails_with_413_before_processing(monkeypatch):
    from fastapi import HTTPException
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence

    async def _noop() -> None:
        return None

    monkeypatch.setattr(video, "MAX_VIDEO_INPUTS", 2)
    with pytest.raises(HTTPException) as err:
        await persistence._expand_media_urls_or_raise(
            media_type="video",
            url_list=[],
            uploaded_count=3,
            admit_after_duplicate_check=None,
            record_upload_bytes=_noop,
        )
    assert err.value.status_code == 413
