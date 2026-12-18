# tests/Storage/test_filesystem_storage.py
"""
Unit tests for the FileSystemStorage backend.

Tests cover:
- File store and retrieve operations
- Path traversal prevention
- File existence checks and deletion
- File size and checksum computation
- Path validation and sanitization
"""
import asyncio
import os
import tempfile
from io import BytesIO
from pathlib import Path, PureWindowsPath
from threading import Event

import pytest

from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
from tldw_Server_API.app.core.Storage.storage_interface import StorageError


@pytest.fixture
def storage_backend():
    """Create a FileSystemStorage instance with a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield FileSystemStorage(base_path=tmpdir)


@pytest.fixture
def event_loop():
    """Create an event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


def run_async(coro):


    """Helper to run async functions in sync tests."""
    return asyncio.get_event_loop().run_until_complete(coro)


class TestFileSystemStorageBasic:
    """Basic storage operations."""

    @pytest.mark.unit
    def test_store_and_retrieve_bytes(self, storage_backend):
        """Test storing and retrieving bytes data."""
        async def _test():
            data = b"test PDF content here"
            path = await storage_backend.store("user1", 123, "test.pdf", data)

            # Verify path structure
            assert path == "user1/media/123/test.pdf"

            # Retrieve and verify content
            retrieved = await storage_backend.retrieve(path)
            assert retrieved.read() == data

        asyncio.run(_test())

    @pytest.mark.unit
    def test_store_and_retrieve_file_like(self, storage_backend):
        """Test storing data from a file-like object."""
        async def _test():
            data = b"file-like object content"
            file_obj = BytesIO(data)

            path = await storage_backend.store("user2", 456, "doc.pdf", file_obj)

            retrieved = await storage_backend.retrieve(path)
            assert retrieved.read() == data

        asyncio.run(_test())

    @pytest.mark.unit
    def test_store_creates_directories(self, storage_backend):
        """Test that store creates necessary directories."""
        async def _test():
            path = await storage_backend.store("newuser", 999, "file.pdf", b"data")

            # Verify directories were created
            full_path = storage_backend.base_path / path
            assert full_path.exists()
            assert full_path.parent.exists()

        asyncio.run(_test())

    @pytest.mark.unit
    def test_retrieve_nonexistent_raises(self, storage_backend):
        """Test that retrieving a non-existent file raises FileNotFoundError."""
        async def _test():
            with pytest.raises(FileNotFoundError):
                await storage_backend.retrieve("user1/media/1/nonexistent.pdf")

        asyncio.run(_test())

    @pytest.mark.unit
    def test_store_removes_partial_file_when_stream_read_fails(self, storage_backend):
        """A failed streamed write must not leave partial content at the final storage path."""

        class FailingStream:
            def __init__(self):
                self.calls = 0

            def read(self, _size):
                self.calls += 1
                if self.calls == 1:
                    return b"partial"
                raise OSError("stream failed")

            def seek(self, _offset):
                return 0

        async def _test():
            with pytest.raises(StorageError):
                await storage_backend.store("user1", 1, "file.bin", FailingStream())

            final_path = storage_backend.base_path / "user1" / "media" / "1" / "file.bin"
            assert not final_path.exists()
            leftovers = [
                path
                for path in storage_backend.base_path.rglob("*")
                if path.is_file()
            ]
            assert leftovers == []

        asyncio.run(_test())


@pytest.mark.asyncio
async def test_cancelled_streamed_write_releases_its_temp_file(storage_backend):
    """Cancellation between chunks keeps the previously published key intact."""
    entered, release = Event(), Event()

    class Source:
        first = True

        def read(self, _size):
            if self.first:
                self.first = False
                return b"partial"
            entered.set()
            if not release.wait(5):
                raise TimeoutError("reader did not resume")
            return b""

    key = await storage_backend.store("owner", 1, "original.bin", b"old")
    writer = asyncio.create_task(storage_backend.store("owner", 1, "original.bin", Source()))
    try:
        assert await asyncio.to_thread(entered.wait, 5)  # nosec B101
        writer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer
    finally:
        release.set()
    original = storage_backend.get_full_path(key)
    assert original.read_bytes() == b"old"  # nosec B101
    assert list(original.parent.iterdir()) == [original]  # nosec B101


class TestFileSystemStoragePathSecurity:
    """Path traversal and security tests."""

    @pytest.mark.unit
    def test_path_traversal_in_user_id_prevented(self, storage_backend):
        """Test that directory traversal in user_id is sanitized."""
        async def _test():
            # Attempt directory traversal via user_id
            path = await storage_backend.store("../etc", 1, "passwd", b"malicious")

            # Should sanitize to safe path
            assert ".." not in path
            assert "etc" in path  # Sanitized form

            # Verify file is within base_path
            full_path = storage_backend.base_path / path
            assert str(full_path.resolve()).startswith(str(storage_backend.base_path))

        asyncio.run(_test())

    @pytest.mark.unit
    def test_path_traversal_in_filename_prevented(self, storage_backend):
        """Test that directory traversal in filename is sanitized."""
        async def _test():
            path = await storage_backend.store("user1", 1, "../../../etc/passwd", b"data")

            # Should sanitize to safe filename
            assert ".." not in path
            assert path.startswith("user1/media/1/")

        asyncio.run(_test())

    @pytest.mark.unit
    def test_backslash_in_path_sanitized(self, storage_backend):
        """Test that backslashes in paths are sanitized."""
        async def _test():
            path = await storage_backend.store("user1", 1, "..\\..\\file.pdf", b"data")

            # Should sanitize backslashes
            assert "\\" not in path

        asyncio.run(_test())

    @pytest.mark.unit
    def test_validate_path_rejects_escape(self, storage_backend):
        """Test that path validation rejects paths outside base directory."""
        # Create a path that resolves outside base_path
        outside_path = storage_backend.base_path.parent / "outside.txt"

        with pytest.raises(StorageError) as exc_info:
            storage_backend._validate_path(outside_path)

        assert "escapes base directory" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert repr(str(outside_path.resolve())) in str(exc_info.value.__cause__)
        assert repr(str(storage_backend.base_path)) in str(exc_info.value.__cause__)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("base", "resolved", "expected"),
        [
            ("C:/storage", "//?/C:/storage/1/media/1/old.pdf", "C:/storage/1/media/1/old.pdf"),
            ("//server/share/storage", "//?/UNC/server/share/storage/old.pdf", "//server/share/storage/old.pdf"),
            ("C:/storage", "//?/C:/storage_evil/secret.pdf", None),
            ("//server/share/storage", "//?/UNC/server/share/storage_evil/secret.pdf", None),
        ],
    )
    def test_extended_windows_resolution_keeps_storage_boundary(
        self, storage_backend, base: str, resolved: str, expected: str | None
    ):
        """Windows device spelling must not change the resolved path's owner."""
        storage_backend.base_path = PureWindowsPath(base)

        class ResolvedTarget:
            def resolve(self):
                return PureWindowsPath(resolved)

        if expected is not None:
            assert storage_backend._validate_path(ResolvedTarget()) == PureWindowsPath(expected)
        else:
            with pytest.raises(StorageError, match="escapes base directory"):
                storage_backend._validate_path(ResolvedTarget())

    @pytest.mark.unit
    def test_validate_path_rejects_sibling_prefix_escape(self, tmp_path):
        """Sibling directories whose names share the base prefix must not pass containment."""
        base_path = tmp_path / "store"
        base_path.mkdir()
        sibling_path = tmp_path / "store_evil"
        sibling_path.mkdir()
        escaped_file = sibling_path / "secret.txt"
        escaped_file.write_text("secret", encoding="utf-8")

        storage = FileSystemStorage(base_path=base_path)
        escaped_storage_path = "../store_evil/secret.txt"

        with pytest.raises(StorageError):
            storage._validate_path(escaped_file)

        async def _test():
            assert await storage.exists(escaped_storage_path) is False
            with pytest.raises(StorageError):
                await storage.get_size(escaped_storage_path)
            with pytest.raises(StorageError):
                await storage.retrieve(escaped_storage_path)

        asyncio.run(_test())


class TestFileSystemStorageExistsAndDelete:
    """File existence and deletion tests."""

    @pytest.mark.unit
    def test_exists_returns_true_for_existing_file(self, storage_backend):
        """Test that exists returns True for files that exist."""
        async def _test():
            path = await storage_backend.store("user1", 1, "file.pdf", b"data")
            assert await storage_backend.exists(path) is True

        asyncio.run(_test())

    @pytest.mark.unit
    def test_exists_returns_false_for_missing_file(self, storage_backend):
        """Test that exists returns False for files that don't exist."""
        async def _test():
            assert await storage_backend.exists("user1/media/1/missing.pdf") is False

        asyncio.run(_test())

    @pytest.mark.unit
    def test_delete_removes_file(self, storage_backend):
        """Test that delete removes the file."""
        async def _test():
            path = await storage_backend.store("user1", 1, "file.pdf", b"data")
            assert await storage_backend.exists(path) is True

            deleted = await storage_backend.delete(path)
            assert deleted is True
            assert await storage_backend.exists(path) is False

        asyncio.run(_test())

    @pytest.mark.unit
    def test_delete_returns_false_for_missing(self, storage_backend):
        """Test that delete returns False for non-existent files."""
        async def _test():
            deleted = await storage_backend.delete("user1/media/1/nonexistent.pdf")
            assert deleted is False

        asyncio.run(_test())

    @pytest.mark.unit
    def test_delete_tolerates_another_cleaner_removing_the_file(self, storage_backend: FileSystemStorage, monkeypatch: pytest.MonkeyPatch) -> None:
        """A file disappearing during deletion is reported as already absent."""
        from tldw_Server_API.app.core.Storage import filesystem_storage

        async def _test() -> None:
            """Exercise deletion while another cleaner removes the same file."""
            path = await storage_backend.store("user1", 1, "file.pdf", b"data")

            async def concurrent_remove(full_path: Path) -> None:
                """Remove the file before reporting the competing deletion's missing-file error."""
                full_path.unlink()
                raise FileNotFoundError(str(full_path))

            monkeypatch.setattr(filesystem_storage.aiofiles.os, "remove", concurrent_remove)
            assert await storage_backend.delete(path) is False

        asyncio.run(_test())

    @pytest.mark.unit
    def test_delete_cleans_empty_directories(self, storage_backend):
        """Test that delete removes empty parent directories."""
        async def _test():
            path = await storage_backend.store("user1", 1, "file.pdf", b"data")
            full_path = storage_backend.base_path / path

            # Verify parent directories exist
            media_dir = full_path.parent  # user1/media/1/
            assert media_dir.exists()

            # Delete file
            await storage_backend.delete(path)

            # Empty parent directories should be cleaned up
            # (the cleanup is best-effort, so we just check the file is gone)
            assert not full_path.exists()

        asyncio.run(_test())

    @pytest.mark.unit
    def test_delete_tolerates_file_removed_during_resolution(self, storage_backend, tmp_path, monkeypatch):
        """A concurrently unlinked leaf can resolve to a native deleted-file tombstone."""
        from tldw_Server_API.app.core.Storage import filesystem_storage

        async def _test():
            path = await storage_backend.store("user1", 1, "file.pdf", b"data")
            full_path = storage_backend.base_path / path
            tombstone = tmp_path / "deleted-file-tombstone"
            tombstone.write_bytes(b"untouched")
            real_realpath = os.path.realpath

            def realpath_during_delete(candidate, *args, **kwargs):
                if os.path.normpath(str(candidate)) == os.path.normpath(str(full_path)):
                    if full_path.exists():
                        full_path.unlink()
                    return str(tombstone)
                return real_realpath(candidate, *args, **kwargs)

            monkeypatch.setattr(os.path, "realpath", realpath_during_delete)
            monkeypatch.setattr(filesystem_storage.aiofiles.os, "remove", lambda *_: pytest.fail("absent delete must not perform I/O"))
            assert await storage_backend.delete(path) is False
            assert not full_path.exists()
            assert tombstone.read_bytes() == b"untouched"

        asyncio.run(_test())

    @pytest.mark.unit
    @pytest.mark.parametrize("exists", [False, True])
    def test_delete_rejects_outside_parent_even_when_leaf_is_absent(self, storage_backend, tmp_path, exists):
        """Idempotent absence must not turn an outside storage path into an accepted one."""
        outside = tmp_path / "outside.pdf"
        if exists:
            outside.write_bytes(b"untouched")
        with pytest.raises(StorageError) as original_error:
            storage_backend._validate_path(outside)
        with pytest.raises(StorageError, match="escapes base directory") as delete_error:
            asyncio.run(storage_backend.delete(str(outside)))
        assert delete_error.value.path == original_error.value.path
        assert str(delete_error.value) == str(original_error.value)
        assert delete_error.value.args == original_error.value.args
        if exists:
            assert outside.read_bytes() == b"untouched"

    @pytest.mark.unit
    @pytest.mark.parametrize("leaf_kind", ["file", "dangling_symlink"])
    def test_delete_rejects_uncontained_resolution_when_leaf_is_present(self, storage_backend, tmp_path, monkeypatch, leaf_kind):
        """A failed exists check must not excuse an existing leaf or dangling symlink."""
        full_path = storage_backend.base_path / "file.pdf"
        outside = tmp_path / "outside.pdf"
        if leaf_kind == "file":
            full_path.write_bytes(b"untouched")
        else:
            try:
                full_path.symlink_to(outside)
            except (OSError, NotImplementedError):
                pytest.skip("filesystem does not support file symlinks")
        real_realpath = os.path.realpath

        def realpath_outside(candidate, *args, **kwargs):
            if os.path.normpath(str(candidate)) == os.path.normpath(str(full_path)):
                return str(outside)
            return real_realpath(candidate, *args, **kwargs)

        monkeypatch.setattr(os.path, "realpath", realpath_outside)
        with pytest.raises(StorageError, match="escapes base directory"):
            asyncio.run(storage_backend.delete("file.pdf"))
        assert full_path.lstat()
        if leaf_kind == "file":
            assert full_path.read_bytes() == b"untouched"

    @pytest.mark.unit
    def test_delete_preserves_validation_failure_when_absence_cannot_be_proven(self, storage_backend, tmp_path, monkeypatch):
        """A permission failure is not evidence that an uncontained leaf disappeared."""
        full_path = storage_backend.base_path / "file.pdf"
        real_realpath = os.path.realpath
        lstat = type(full_path).lstat

        def realpath_outside(candidate, *args, **kwargs):
            if os.path.normpath(str(candidate)) == os.path.normpath(str(full_path)):
                return str(tmp_path / "outside.pdf")
            return real_realpath(candidate, *args, **kwargs)

        def denied_lstat(candidate, *args, **kwargs):
            if candidate == full_path:
                raise PermissionError("lookup denied")
            return lstat(candidate, *args, **kwargs)

        monkeypatch.setattr(os.path, "realpath", realpath_outside)
        monkeypatch.setattr(type(full_path), "lstat", denied_lstat)
        with pytest.raises(StorageError, match="escapes base directory"):
            asyncio.run(storage_backend.delete("file.pdf"))

    @pytest.mark.unit
    def test_delete_preserves_invalid_leaf_validation_error(self, storage_backend):
        """Malformed names must keep their storage validation error, not an lstat error."""
        with pytest.raises(StorageError, match="Invalid path"):
            asyncio.run(storage_backend.delete("invalid\x00.pdf"))


class TestFileSystemStorageSizeAndChecksum:
    """File size and checksum tests."""

    @pytest.mark.unit
    def test_get_size_returns_correct_size(self, storage_backend):
        """Test that get_size returns the correct file size."""
        async def _test():
            data = b"x" * 1000
            path = await storage_backend.store("user1", 1, "file.pdf", data)

            size = await storage_backend.get_size(path)
            assert size == 1000

        asyncio.run(_test())

    @pytest.mark.unit
    def test_get_size_raises_for_missing(self, storage_backend):
        """Test that get_size raises for non-existent files."""
        async def _test():
            with pytest.raises(FileNotFoundError):
                await storage_backend.get_size("user1/media/1/missing.pdf")

        asyncio.run(_test())

    @pytest.mark.unit
    def test_compute_checksum_sha256(self, storage_backend):
        """Test that compute_checksum returns correct SHA-256 hash."""
        async def _test():
            data = b"test content for hashing"
            path = await storage_backend.store("user1", 1, "file.pdf", data)

            checksum = await storage_backend.compute_checksum(path)

            # SHA-256 produces 64 hex characters
            assert len(checksum) == 64

            # Verify it's a valid hex string
            int(checksum, 16)

        asyncio.run(_test())

    @pytest.mark.unit
    def test_compute_checksum_md5(self, storage_backend):
        """Test that compute_checksum works with MD5 algorithm."""
        async def _test():
            data = b"test content"
            path = await storage_backend.store("user1", 1, "file.pdf", data)

            checksum = await storage_backend.compute_checksum(path, algorithm="md5")

            # MD5 produces 32 hex characters
            assert len(checksum) == 32

        asyncio.run(_test())

    @pytest.mark.unit
    def test_compute_checksum_raises_for_missing(self, storage_backend):
        """Test that compute_checksum raises for non-existent files."""
        async def _test():
            with pytest.raises(FileNotFoundError):
                await storage_backend.compute_checksum("user1/media/1/missing.pdf")

        asyncio.run(_test())


class TestFileSystemStorageStreaming:
    """Tests for streaming file retrieval."""

    @pytest.mark.unit
    def test_retrieve_stream_yields_chunks(self, storage_backend):
        """Test that retrieve_stream yields file content in chunks."""
        async def _test():
            # Store a file larger than chunk size
            data = b"x" * 200000  # 200KB
            path = await storage_backend.store("user1", 1, "large.pdf", data)

            # Retrieve via streaming
            chunks = []
            async for chunk in storage_backend.retrieve_stream(path, chunk_size=65536):
                chunks.append(chunk)

            # Should have multiple chunks
            assert len(chunks) > 1

            # Concatenated chunks should equal original data
            assert b"".join(chunks) == data

        asyncio.run(_test())

    @pytest.mark.unit
    def test_retrieve_stream_small_file(self, storage_backend):
        """Test that retrieve_stream works for small files."""
        async def _test():
            data = b"small file content"
            path = await storage_backend.store("user1", 1, "small.pdf", data)

            chunks = []
            async for chunk in storage_backend.retrieve_stream(path):
                chunks.append(chunk)

            # Small file should come in one chunk
            assert len(chunks) == 1
            assert chunks[0] == data

        asyncio.run(_test())

    @pytest.mark.unit
    def test_retrieve_stream_raises_for_missing(self, storage_backend):
        """Test that retrieve_stream raises for non-existent files."""
        async def _test():
            chunks = []
            with pytest.raises(FileNotFoundError):
                async for chunk in storage_backend.retrieve_stream("nonexistent.pdf"):
                    chunks.append(chunk)

        asyncio.run(_test())


class TestFileSystemStorageMisc:
    """Miscellaneous tests."""

    @pytest.mark.unit
    def test_get_url_returns_none(self, storage_backend):
        """Test that get_url returns None (filesystem doesn't support public URLs)."""
        result = storage_backend.get_url("some/path.pdf")
        assert result is None

    @pytest.mark.unit
    def test_get_full_path(self, storage_backend):
        """Test that get_full_path returns the correct absolute path."""
        async def _test():
            path = await storage_backend.store("user1", 1, "file.pdf", b"data")
            full_path = storage_backend.get_full_path(path)

            assert full_path == storage_backend.base_path / path
            assert full_path.is_absolute()

        asyncio.run(_test())

    @pytest.mark.unit
    def test_sanitize_empty_string(self, storage_backend):
        """Test that sanitizing an empty string returns 'unnamed'."""
        result = storage_backend._sanitize_path_component("")
        assert result == "unnamed"

    @pytest.mark.unit
    def test_sanitize_only_dots(self, storage_backend):
        """Test that sanitizing a string of only dots is handled safely."""
        result = storage_backend._sanitize_path_component("...")
        # The dots get replaced with underscores, then trailing dots stripped
        assert ".." not in result  # No path traversal
        assert result  # Not empty


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["sibling", "absolute", "parent", "empty", "dot", "nul", "directory_link", "leaf_link"]
)
async def test_reject_invalid_storage_keys_across_file_operations(tmp_path: Path, kind: str) -> None:
    """Only ordinary, relative keys may address files, including through range readers."""
    root = tmp_path / "store"
    target = root / "nested" / "record.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"retained")
    sibling = tmp_path / "store-sibling"
    sibling.mkdir()
    storage = FileSystemStorage(root)
    keys = {
        "sibling": "../store-sibling/record.pdf",
        "absolute": str(target),
        "parent": "nested/../nested/record.pdf",
        "empty": "",
        "dot": ".",
        "nul": "record\x00.pdf",
    }
    if kind.endswith("_link"):
        link = root / "alias"
        directory = kind == "directory_link"
        try:
            link.symlink_to(target.parent if directory else target, target_is_directory=directory)
        except (NotImplementedError, OSError):
            pytest.skip("symlinks unavailable")
        key = "alias/record.pdf" if directory else "alias"
    else:
        key = keys[kind]

    assert not await storage.exists(key)
    with pytest.raises(StorageError):
        storage.get_full_path(key)
    for method in (storage.retrieve, storage.get_size, storage.compute_checksum, storage.delete):
        with pytest.raises(StorageError):
            await method(key)
    for stream in (
        storage.retrieve_stream(key),
        storage.retrieve_range(key, 0, 3),
        storage.retrieve_range_stream(key, 0, 2),
    ):
        with pytest.raises(StorageError):
            await stream.__anext__()
    assert target.read_bytes() == b"retained"
    assert list(sibling.iterdir()) == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_storage_never_follows_a_link_to_a_sibling_for_writes_or_cleanup(tmp_path: Path) -> None:
    """A sibling with a common name prefix is not a storage subdirectory."""
    root = tmp_path / "store"
    root.mkdir()
    sibling = tmp_path / "store-other"
    empty = sibling / "empty"
    empty.mkdir(parents=True)
    try:
        (root / "alias").symlink_to(sibling, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks unavailable")
    storage = FileSystemStorage(root)
    with pytest.raises(StorageError):
        await storage.store("alias", 1, "file.pdf", b"content")
    await storage._cleanup_empty_dirs(root / "alias" / "empty")
    assert list(sibling.iterdir()) == [empty]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cleanup_rejects_noncanonical_parent_before_removing_directories(tmp_path: Path) -> None:
    """Cleanup must stop before traversing a parent reference, even inside the root."""
    root = tmp_path / "store"
    keep = root / "keep"
    keep.mkdir(parents=True)
    await FileSystemStorage(root)._cleanup_empty_dirs(keep / ".." / "keep")
    assert keep.is_dir()
