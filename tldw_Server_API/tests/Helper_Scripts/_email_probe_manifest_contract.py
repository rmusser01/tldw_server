"""POSIX metadata inputs for synthetic probe contracts, never Windows ACL proof.

POSIX hosts retain real chmod/stat validation. Windows contract tests substitute
only the owned manifest's permission bits; all file reads and link/type checks
still use that real file. Native Windows manifests remain subject to the
unchanged production validator and its fail-closed permission check.
"""

import os
import stat
from pathlib import Path


class PosixManifestMetadata:
    """Expose controlled POSIX permissions for one real synthetic manifest."""

    def __init__(self, path: Path, permissions: int):
        self.path = path
        self.permissions = permissions

    def is_symlink(self):
        return self.path.is_symlink()

    def is_file(self):
        return self.path.is_file()

    def stat(self):
        metadata = self.path.stat()
        return os.stat_result((stat.S_IFMT(metadata.st_mode) | self.permissions, *metadata[1:]))

    def read_text(self, **kwargs):
        return self.path.read_text(**kwargs)


def posix_manifest_metadata(path: Path, permissions: int):
    """Keep actual POSIX metadata; label the Windows-only contract model."""
    return path if os.name == "posix" else PosixManifestMetadata(path, permissions)


def bind_posix_manifest_contract(validator, manifest: Path, permissions: int):
    """Call the real validator, modeling only the exact owned manifest argument."""

    def validate(path):
        if path == manifest:
            path = posix_manifest_metadata(path, permissions)
        return validator(path)

    return validate
