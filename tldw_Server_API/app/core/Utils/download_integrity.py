"""Representation and file checks for atomic HTTP download publication."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.exceptions import DownloadChecksumError, DownloadError, DownloadQuotaError

if TYPE_CHECKING:
    import httpx


def strong_etag(value: str | None) -> str | None:
    """Accept only a single strong entity tag, never a date or weak validator."""
    if value and re.fullmatch(r'"[!#-~\x80-\xff]*"', value):
        return value
    return None


@dataclass
class DownloadTransfer:
    """Track one staging file and its representation across retry attempts."""

    path: Path
    resume: bool
    checksum: str | None
    checksum_alg: str
    max_bytes_total: int | None
    etag: str | None = None
    total: int | None = None
    offset: int = 0

    def prepare(self, headers: dict[str, str]) -> None:
        """Range requests need a way to verify that prefix and suffix belong together."""
        if not self.resume:
            return
        existing = self.path.stat().st_size if self.path.exists() else 0
        if self.max_bytes_total is not None and existing > self.max_bytes_total:
            raise DownloadQuotaError("Disk quota exceeded before download")
        for key in list(headers):
            if key.lower() in {"range", "if-range"}:
                del headers[key]
        self.offset = existing if self.checksum or self.etag else 0
        if self.offset:
            headers["Range"] = f"bytes={self.offset}-"
            if self.etag:
                headers["If-Range"] = self.etag

    def _expected_size(self, response: httpx.Response, etag: str | None) -> int | None:
        """Check offsets, version continuity and both length declarations before writing."""
        length = response.headers.get("content-length")
        if length is not None and not re.fullmatch(r"[0-9]+", length):
            raise DownloadError("Invalid Content-Length")
        size = int(length) if length is not None else None
        if response.status_code == 200:
            self.offset = 0
            return size
        match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", response.headers.get("content-range", ""), re.I)
        if not self.offset or not match:
            raise DownloadError("Missing or unexpected Content-Range")
        start, end, total = map(int, match.groups())
        if start != self.offset or end < start or end + 1 != total:
            raise DownloadError("Content-Range mismatch")
        if size is not None and size != total - start:
            raise DownloadError("Content-Length mismatch")
        if self.total is not None and self.total != total:
            raise DownloadError("Download size changed during resume")
        if self.etag and etag != self.etag:
            raise DownloadError("Download version changed during resume")
        return total

    def write(self, response: httpx.Response) -> None:
        """Stream into the staging file. Leave publication to the caller after close."""
        etag = strong_etag(response.headers.get("etag"))
        total = self._expected_size(response, etag)
        if self.max_bytes_total is not None and total is not None and total > self.max_bytes_total:
            raise DownloadQuotaError("Disk quota exceeded")
        written = self.offset
        digest = hashlib.new(self.checksum_alg) if self.checksum else None
        with self.path.open("r+b" if self.offset else "wb") as output:
            if self.offset and output.seek(0, 2) != self.offset:
                raise DownloadError("Partial file changed during resume")
            self.etag, self.total = etag, total
            for chunk in response.iter_bytes():
                written += len(chunk)
                if self.max_bytes_total is not None and written > self.max_bytes_total:
                    raise DownloadQuotaError("Disk quota exceeded")
                if total is not None and written > total:
                    raise DownloadError("Content-Length mismatch")
                if output.write(chunk) != len(chunk):
                    raise DownloadError("Incomplete download write")
                if digest is not None and not self.offset:
                    digest.update(chunk)

        if self.path.stat().st_size != written or (total is not None and written != total):
            raise DownloadError("Content-Length mismatch")
        if self.checksum and digest is not None:
            # Only reread a resumed artifact once the transfer is complete. An
            # interrupted attempt never rehashes a potentially large prefix.
            if self.offset:
                with self.path.open("rb") as source:
                    while block := source.read(1024 * 1024):
                        digest.update(block)
            if digest.hexdigest().lower() != self.checksum.lower():
                raise DownloadChecksumError("Checksum validation failed")
