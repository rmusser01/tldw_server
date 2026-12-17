"""Shared yt-dlp byte accounting for video and YouTube audio ingestion."""

from pathlib import Path
from typing import Any


def _positive(value: Any) -> int:
    """Treat invalid or absent advisory sizes as unknown."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def selected_size(info: dict[str, Any] | None) -> int | None:
    """Use selected streams only. The formats catalog lists mutually exclusive alternatives."""
    if not isinstance(info, dict):
        return None
    selected = info.get("requested_formats") or info.get("requested_downloads")
    if selected:
        total = sum(selected_size(item) or 0 for item in selected)
        if total:
            return total
    for name in ("filesize", "filesize_approx", "filesize_before_download", "filesize_after_download"):
        size = _positive(info.get(name))
        if size:
            return size
    return None


class DownloadBudget:
    """Accumulate per-stream high-water marks, including already resumed bytes."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._streams: dict[str, int] = {}
        self._total = 0

    def check(self, size: int) -> None:
        """Apply the same ceiling to the transfer and to each converted output."""
        if self.limit and size > self.limit:
            raise ValueError(f"Media download exceeds the configured limit of {self.limit} bytes.")

    def _progress(self, event: dict[str, Any]) -> None:
        """yt-dlp reports cumulative bytes per filename, including native fragments."""
        if event.get("status") not in {"downloading", "finished"}:
            return
        info = event.get("info_dict") or {}
        filename = event.get("filename")
        part = event.get("tmpfilename")
        # Split tracks can share a format ID. Match each .part with its own final name.
        part_target = str(part).removesuffix(".part") if part else None
        key = str(filename or part_target or info.get("format_id") or "")
        size = _positive(event.get("downloaded_bytes"))
        # A downloader may omit the count or only report a completed file.
        for staging in (part, filename):
            if not staging:
                continue
            try:
                size = max(size, Path(staging).stat().st_size)
                if event["status"] == "downloading":
                    break
            except FileNotFoundError:
                # A rename may already have consumed the part file.
                continue
        previous = self._streams.get(key, 0)
        self._total += max(0, size - previous)
        self._streams[key] = max(previous, size)
        self.check(self._total)

    def _postprocess(self, event: dict[str, Any]) -> None:
        """Inspect the actual ffmpeg input and output even when a downloader omitted progress."""
        info = event.get("info_dict") or {}
        files = info.get("__files_to_merge") or []
        if files and event.get("status") == "started" and event.get("postprocessor") in {None, "Merger"}:
            self.check(sum(Path(path).stat().st_size for path in files))
        path = info.get("filepath")
        if path and Path(path).is_file():
            self.check(Path(path).stat().st_size)

    def configure(self, options: dict[str, Any]) -> None:
        """Bound native buffers, avoid parallel fragment writes and limit ffmpeg output."""
        options["playlist_items"] = "1"
        if not self.limit:
            return
        # A single overflow byte distinguishes an oversized conversion from a valid exact fit.
        size_args = ["-fs", str(self.limit + 1)]
        options.update(
            max_filesize=self.limit,
            buffersize=min(self.limit, 64 * 1024),
            noresizebuffer=True,
            concurrent_fragment_downloads=1,
            hls_prefer_native=True,
            progress_hooks=[self._progress],
            postprocessor_hooks=[self._postprocess],
            postprocessor_args=[*options.get("postprocessor_args", []), *size_args],
            external_downloader_args={"ffmpeg_o": size_args},
        )
