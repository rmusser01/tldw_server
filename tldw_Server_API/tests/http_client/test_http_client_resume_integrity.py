"""A partial HTTP response cannot replace a good destination until it is complete."""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core import http_client as hc
from tldw_Server_API.app.core.exceptions import DownloadError

pytestmark = pytest.mark.unit
_URL = "http://93.184.216.34/asset"
_ONCE = hc.RetryPolicy(attempts=1)
_TWICE = hc.RetryPolicy(attempts=2, backoff_base_ms=1)


@pytest.fixture
def target(tmp_path: Path) -> tuple[Path, Path]:
    """Model an existing valid destination alongside a paused transfer."""
    dest = tmp_path / "asset.bin"
    dest.write_bytes(b"good")
    part = tmp_path / "asset.bin.part"
    part.write_bytes(b"abc")
    return dest, part


def test_complete_digest_before_single_publication(target: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    dest, part = target
    prefix = b"abc" * (1024 * 1024)
    part.write_bytes(prefix)
    expected = prefix + b"def"
    digest = hashlib.sha512(expected).hexdigest().upper()
    original = Path.replace
    published = []
    updates = []
    new_hash = hashlib.new

    class TrackingHash:
        def __init__(self, algorithm: str) -> None:
            self.digest = new_hash(algorithm)

        def update(self, block: bytes) -> None:
            updates.append(len(block))
            self.digest.update(block)

        def hexdigest(self) -> str:
            return self.digest.hexdigest()

    def record_replace(self: Path, path: Path) -> Path:
        published.append((self, path))
        assert path.read_bytes() == b"good"
        return original(self, path)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["range"] == f"bytes={len(prefix)}-"
        assert request.headers["accept-encoding"] == "identity"
        headers = {"Content-Range": f"bytes {len(prefix)}-{len(expected)-1}/{len(expected)}"}
        return httpx.Response(206, headers=headers, content=b"def")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(hashlib, "new", TrackingHash)
        monkeypatch.setattr(Path, "replace", record_replace)
        result = hc.download(
            url=_URL,
            dest=dest,
            client=client,
            resume=True,
            checksum=digest,
            checksum_alg="sha512",
            max_bytes_total=len(expected),
            retry=_ONCE,
        )
    assert published == [(part, dest)]
    assert result.read_bytes() == expected
    assert not part.exists()
    assert sum(updates) == len(expected)
    assert max(updates) <= 1024 * 1024


@pytest.mark.parametrize(
    ("range_header", "length", "suffix"),
    [
        (None, "3", b"def"),
        ("bytes 2-4/5", "3", b"def"),
        ("bytes 3-5/7", "3", b"def"),
        ("bytes 3-5/*", "3", b"def"),
        ("bytes 3-2/3", "3", b"def"),
        ("bytes 3-5/6", "4", b"def"),
        ("bytes 3-5/6", None, b"de"),
        ("bytes 3-5/6", None, b"defg"),
    ],
)
def test_rejects_invalid_or_incomplete_ranges(
    target: tuple[Path, Path], range_header: str | None, length: str | None, suffix: bytes
) -> None:
    dest, part = target
    headers = {"ETag": '"v1"'}
    if range_header is not None:
        headers["Content-Range"] = range_header
    if length is not None:
        headers["Content-Length"] = length

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["range"] == "bytes=3-"
        return httpx.Response(206, headers=headers, stream=httpx.ByteStream(suffix))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, pytest.raises(DownloadError):
        hc.download(
            url=_URL,
            dest=dest,
            client=client,
            resume=True,
            headers={"If-Range": '"v1"'},
            retry=_ONCE,
        )
    assert dest.read_bytes() == b"good"
    assert not part.exists()


@pytest.mark.parametrize("limit", [2, 5])
def test_resume_quota_includes_prefix(target: tuple[Path, Path], limit: int) -> None:
    dest, part = target

    def handler(request: httpx.Request) -> httpx.Response:
        assert limit > 3
        return httpx.Response(206, headers={"Content-Range": "bytes 3-5/6"}, content=b"def")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, pytest.raises(DownloadError, match="quota"):
        hc.download(
            url=_URL,
            dest=dest,
            client=client,
            resume=True,
            checksum=hashlib.sha256(b"abcdef").hexdigest(),
            max_bytes_total=limit,
            retry=_ONCE,
        )
    assert dest.read_bytes() == b"good"
    assert not part.exists()


def test_stale_prefix_without_proof_restarts_in_full(target: tuple[Path, Path]) -> None:
    dest, part = target

    def handler(request: httpx.Request) -> httpx.Response:
        if "range" in request.headers:
            return httpx.Response(206, headers={"Content-Range": "bytes 3-5/6"}, content=b"123")
        return httpx.Response(200, content=b"XYZ123")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hc.download(url=_URL, dest=dest, client=client, resume=True, retry=_ONCE)
    assert dest.read_bytes() == b"XYZ123"
    assert not part.exists()


class Interrupted(httpx.SyncByteStream):
    """Transport interruption after the first valid chunk."""

    def __iter__(self) -> Iterator[bytes]:
        yield b"abc"
        raise httpx.ReadError("connection lost")


@pytest.mark.parametrize("outcome", ["same", "changed", "wrong-size", "restart", "interrupted"])
def test_retry_requires_representation_continuity(target: tuple[Path, Path], outcome: str) -> None:
    dest, part = target
    part.unlink()
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(200, headers={"ETag": '"v1"', "Content-Length": "6"}, stream=Interrupted())
        assert request.headers["range"] == "bytes=3-"
        assert request.headers["if-range"] == '"v1"'
        if outcome == "restart":
            return httpx.Response(200, headers={"ETag": '"v2"'}, content=b"new")
        headers = {"Content-Range": "bytes 3-5/6", "ETag": '"v2"' if outcome == "changed" else '"v1"'}
        if outcome == "wrong-size":
            headers["Content-Range"] = "bytes 3-6/7"
            return httpx.Response(206, headers=headers, content=b"defg")
        if outcome == "interrupted":
            return httpx.Response(206, headers=headers, stream=Interrupted())
        return httpx.Response(206, headers=headers, content=b"def")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        if outcome in {"same", "restart"}:
            hc.download(url=_URL, dest=dest, client=client, resume=True, retry=_TWICE)
            assert dest.read_bytes() == (b"abcdef" if outcome == "same" else b"new")
        else:
            with pytest.raises(DownloadError):
                hc.download(url=_URL, dest=dest, client=client, resume=True, retry=_TWICE)
            assert dest.read_bytes() == b"good"
    assert len(attempts) == 2
    assert not part.exists()


def test_ignored_range_still_checks_full_length(target: tuple[Path, Path]) -> None:
    dest, part = target

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "9"}, content=b"short")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, pytest.raises(DownloadError):
        hc.download(
            url=_URL, dest=dest, client=client, resume=True, checksum=hashlib.sha256(b"short").hexdigest(), retry=_ONCE
        )
    assert dest.read_bytes() == b"good"
    assert not part.exists()


@pytest.mark.parametrize("etag", [None, 'W/"weak"', "malformed"])
def test_retry_without_strong_validator_restarts(target: tuple[Path, Path], etag: str | None) -> None:
    dest, part = target
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        assert "range" not in request.headers
        assert "if-range" not in request.headers
        if len(attempts) == 1:
            return httpx.Response(200, headers={"ETag": etag} if etag else {}, stream=Interrupted())
        return httpx.Response(200, content=b"changed")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hc.download(url=_URL, dest=dest, client=client, resume=True, retry=_TWICE)
    assert len(attempts) == 2
    assert dest.read_bytes() == b"changed"
    assert not part.exists()


def test_bad_partial_digest_retries_from_zero(target: tuple[Path, Path]) -> None:
    dest, part = target
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.headers.get("range"))
        if len(requests) == 1:
            return httpx.Response(206, headers={"Content-Range": "bytes 3-5/6"}, content=b"def")
        assert dest.read_bytes() == b"good"
        return httpx.Response(200, content=b"XYZdef")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hc.download(
            url=_URL,
            dest=dest,
            client=client,
            resume=True,
            checksum=hashlib.sha256(b"XYZdef").hexdigest(),
            retry=_TWICE,
        )
    assert requests == ["bytes=3-", None]
    assert dest.read_bytes() == b"XYZdef"
    assert not part.exists()


def test_over_quota_prefix_does_not_retry_network(target: tuple[Path, Path]) -> None:
    dest, part = target

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("quota must be enforced before network access")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, pytest.raises(DownloadError, match="quota"):
        hc.download(url=_URL, dest=dest, client=client, resume=True, max_bytes_total=2, retry=_TWICE)
    assert dest.read_bytes() == b"good"
    assert not part.exists()


def test_unknown_length_stream_checks_limit_before_writing(target: tuple[Path, Path]) -> None:
    dest, part = target

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=httpx.ByteStream(b"oversize"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, pytest.raises(DownloadError, match="quota"):
        hc.download(url=_URL, dest=dest, client=client, resume=True, max_bytes_total=5, retry=_ONCE)
    assert dest.read_bytes() == b"good"
    assert not part.exists()
