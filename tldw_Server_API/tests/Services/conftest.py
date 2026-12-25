"""Narrow test support for platform-dependent service contracts."""

import os
import stat
from pathlib import Path

import pytest


@pytest.fixture
def media_directory_api(tmp_path, monkeypatch):
    """Run the same inventory scenarios where native directory handles are unavailable."""
    from tldw_Server_API.app.services import media_files_cleanup_service as cleanup

    if (
        hasattr(cleanup.os, "O_DIRECTORY")
        and hasattr(cleanup.os, "O_NOFOLLOW")
        and cleanup.os.open in cleanup.os.supports_dir_fd
        and cleanup.os.stat in cleanup.os.supports_dir_fd
        and cleanup.os.unlink in cleanup.os.supports_dir_fd
        and cleanup.os.listdir in cleanup.os.supports_fd
    ):
        return

    root = tmp_path.resolve(strict=True)

    class FixtureDirectories:
        """Model the calls on real, controlled test files only. No concurrent mutation safety."""

        O_RDONLY, O_DIRECTORY, O_NOFOLLOW = 0, 1, 2
        path = os.path
        listdir = staticmethod(os.listdir)
        fstat = staticmethod(os.lstat)

        @staticmethod
        def _child(parent, name):
            if not name or name in (".", "..") or Path(name).name != name:
                raise ValueError("expected one entry name")
            if not parent.is_relative_to(root) or parent.resolve() != parent:
                raise ValueError("outside fixture")
            return parent / name

        def open(self, name, flags, *, dir_fd):
            if flags != self.O_DIRECTORY | self.O_NOFOLLOW:
                pytest.fail("directory handles require both directory and no-follow flags")
            if dir_fd is None:
                path = root / Path(name).relative_to(tmp_path)
            else:
                path = self._child(dir_fd, name)
            if ".." in path.parts or not path.is_relative_to(root) or path.resolve() != path:
                raise ValueError("outside fixture")
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise NotADirectoryError(name)
            return path

        @staticmethod
        def close(directory):
            pass

        def stat(self, name, *, dir_fd, follow_symlinks):
            if follow_symlinks:
                pytest.fail("the cleanup scan must never follow symlinks")
            return self._child(dir_fd, name).lstat()

        def unlink(self, name, *, dir_fd):
            self._child(dir_fd, name).unlink()

    monkeypatch.setattr(cleanup, "os", FixtureDirectories())
