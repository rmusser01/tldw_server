"""Defensive coverage of the bounded local ZIP and npm TGZ reader."""

import io
import stat
import tarfile
import warnings
import zipfile

import pytest

from tldw_Server_API.app.core.Persona.visual_portability.safe_archive import (
    SafeArchiveError,
    SafeArchiveLimits,
    inspect_safe_archive,
    open_archive_member,
)


def _write_archive(tmp_path, archive_format, entries, *, compression=zipfile.ZIP_STORED):
    path = tmp_path / "untrusted-upload.bin"
    if archive_format == "zip":
        with warnings.catch_warnings(), zipfile.ZipFile(path, "w", compression=compression) as archive:
            warnings.simplefilter("ignore", UserWarning)
            for info, data in entries:
                archive.writestr(info, data)
    else:
        with tarfile.open(path, "w:gz", format=tarfile.PAX_FORMAT) as archive:
            for info, data in entries:
                info = tarfile.TarInfo(info) if isinstance(info, str) else info
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
def test_signature_detection_and_bounded_member_reads(tmp_path, archive_format):
    payload = b"0123456789" * 20_000
    path = _write_archive(tmp_path, archive_format, [("package/assets/待機.webm", payload)])
    index = inspect_safe_archive(path, SafeArchiveLimits(max_compression_ratio=2000))

    assert index.format == archive_format
    assert tuple(index.members) == ("package/assets/待機.webm",)
    with open_archive_member(index, "package/assets/待機.webm") as stream:
        chunks = list(iter(lambda: stream.read(10_000_000), b""))
    assert max(map(len, chunks)) <= 64 * 1024
    assert b"".join(chunks) == payload


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
def test_inspection_never_reads_the_underlying_file_without_a_size(tmp_path, monkeypatch, archive_format):
    path = _write_archive(tmp_path, archive_format, [("clip.webm", b"1234")])
    original_open = type(path).open

    class CheckedRead:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def read(self, size):
            assert size >= 0
            return self.handle.read(size)

    def checked_open(target, mode, *args, **kwargs):
        handle = original_open(target, mode, *args, **kwargs)
        return CheckedRead(handle) if target == path and mode == "rb" else handle

    monkeypatch.setattr(type(path), "open", checked_open)

    assert inspect_safe_archive(path).members["clip.webm"].size == 4


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
@pytest.mark.parametrize("name", ["../asset.webm", "/asset.webm", "assets\\asset.webm", "C:/asset.webm"])
def test_unsafe_paths_are_rejected(tmp_path, archive_format, name):
    member = name
    if archive_format == "zip":
        member = zipfile.ZipInfo()
        member.filename = name  # On Windows, ZipInfo(name) would turn the backslash into a safe slash.
    path = _write_archive(tmp_path, archive_format, [(member, b"asset")])

    with pytest.raises(SafeArchiveError, match="unsafe_archive_member"):
        inspect_safe_archive(path)


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
def test_duplicate_normalized_member_is_rejected(tmp_path, archive_format):
    path = _write_archive(tmp_path, archive_format, [("a/./clip.webm", b"1"), ("a/clip.webm", b"2")])

    with pytest.raises(SafeArchiveError, match="duplicate_archive_member"):
        inspect_safe_archive(path)


@pytest.mark.parametrize("mode", [stat.S_IFLNK, stat.S_IFCHR, stat.S_IFIFO])
def test_zip_special_members_are_rejected(tmp_path, mode):
    info = zipfile.ZipInfo("clip.webm")
    info.create_system = 3
    info.external_attr = mode << 16
    path = _write_archive(tmp_path, "zip", [(info, b"")])

    with pytest.raises(SafeArchiveError, match="unsafe_archive_member"):
        inspect_safe_archive(path)


def test_zip_encrypted_member_is_rejected(tmp_path):
    path = _write_archive(tmp_path, "zip", [("clip.webm", b"asset")])
    content = bytearray(path.read_bytes())
    central_header = content.index(b"PK\x01\x02")
    content[central_header + 8] |= 1
    path.write_bytes(content)

    with pytest.raises(SafeArchiveError, match="encrypted"):
        inspect_safe_archive(path)


def test_zip_unix_link_metadata_is_rejected(tmp_path):
    info = zipfile.ZipInfo("clip.webm")
    data = bytes(12) + b"target.webm"
    info.extra = b"\x0d\x00" + len(data).to_bytes(2, "little") + data
    path = _write_archive(tmp_path, "zip", [(info, b"asset")])

    with pytest.raises(SafeArchiveError, match="unsafe_archive_member"):
        inspect_safe_archive(path)


@pytest.mark.parametrize("member_type", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.FIFOTYPE])
def test_tgz_special_members_are_rejected(tmp_path, member_type):
    info = tarfile.TarInfo("clip.webm")
    info.type = member_type
    path = _write_archive(tmp_path, "tgz", [(info, b"")])

    with pytest.raises(SafeArchiveError, match="unsafe_archive_member"):
        inspect_safe_archive(path)


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
@pytest.mark.parametrize("name,data", [("hidden.TgZ", b"ordinary"), ("ordinary.bin", b"PK\x03\x04contents")])
def test_nested_archive_extension_and_signature_are_rejected(tmp_path, archive_format, name, data):
    path = _write_archive(tmp_path, archive_format, [(name, data)])

    with pytest.raises(SafeArchiveError, match="nested_archive_member"):
        inspect_safe_archive(path)


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
@pytest.mark.parametrize(
    "limits,error",
    [
        (SafeArchiveLimits(max_members=1), "too_many_archive_members"),
        (SafeArchiveLimits(max_member_bytes=20), "archive_member_too_large"),
        (SafeArchiveLimits(max_total_expanded_bytes=50), "archive_expanded_size_exceeded"),
        (SafeArchiveLimits(max_archive_bytes=40), "archive_size_exceeded"),
    ],
)
def test_archive_limits(tmp_path, archive_format, limits, error):
    path = _write_archive(tmp_path, archive_format, [("a.txt", b"a" * 30), ("b.txt", b"b" * 30)])

    with pytest.raises(SafeArchiveError, match=error):
        inspect_safe_archive(path, limits)


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
def test_compression_ratio_is_bounded(tmp_path, archive_format):
    path = _write_archive(tmp_path, archive_format, [("data.bin", b"\0" * 8192)], compression=zipfile.ZIP_DEFLATED)

    with pytest.raises(SafeArchiveError, match="archive_compression_ratio_exceeded"):
        inspect_safe_archive(path, SafeArchiveLimits(max_compression_ratio=4))


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
def test_changed_archive_cannot_reopen_reviewed_member(tmp_path, archive_format):
    path = _write_archive(tmp_path, archive_format, [("a.txt", b"reviewed")])
    index = inspect_safe_archive(path)
    path.unlink()
    _write_archive(tmp_path, archive_format, [("a.txt", b"changed!")])

    with pytest.raises(SafeArchiveError, match="archive_changed"):
        with open_archive_member(index, "a.txt"):
            pytest.fail("changed archive was opened")


@pytest.mark.parametrize("archive_format", ["zip", "tgz"])
def test_invalid_archive_data_is_rejected(tmp_path, archive_format):
    path = _write_archive(tmp_path, archive_format, [("a.txt", b"reviewed")])
    with path.open("r+b") as handle:
        handle.seek(-10, io.SEEK_END)
        handle.truncate()

    with pytest.raises(SafeArchiveError, match="invalid_archive"):
        inspect_safe_archive(path)
