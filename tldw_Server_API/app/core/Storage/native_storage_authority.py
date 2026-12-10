"""Immutable native storage snapshots shared by the registry and its consumers."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import urlsplit


def _identity(*values: object) -> None:
    for value in values:
        if type(value) is not str or not value.strip() or any(ord(char) < 32 for char in value):
            raise ValueError("invalid_native_identity")
        value.encode("utf-8")


def _integer(value: object, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise ValueError("invalid_native_integer")


def _canonical_path(value: str) -> bool:
    path = Path(value)
    return path.is_absolute() and ".." not in path.parts and str(path) == value


@dataclass(frozen=True)
class NativeStorageAuthority:
    """Enrolled ready metadata. The adapter still verifies the physical authority."""

    authority_id: str
    root_generation: str
    host_id: str
    user_id: int
    user_pool_id: str
    root: Path
    filesystem_type: str
    root_device: int
    root_inode: int
    permanent_identities: tuple[tuple[str, int, int], ...]
    inventory_digest: str

    def __post_init__(self) -> None:
        _identity(self.authority_id, self.root_generation, self.host_id, self.user_pool_id, self.filesystem_type)
        _integer(self.user_id, 1)
        _integer(self.root_device)
        _integer(self.root_inode, 1)
        if type(self.inventory_digest) is not str or re.fullmatch(r"[0-9a-f]{64}", self.inventory_digest) is None:
            raise ValueError("invalid_native_digest")
        if not isinstance(self.root, Path) or not _canonical_path(str(self.root)):
            raise ValueError("invalid_native_root")
        _identity(str(self.root))
        if not isinstance(self.permanent_identities, (tuple, list)) or not 1 <= len(self.permanent_identities) <= 128:
            raise ValueError("invalid_native_permanent_identities")
        identities = []
        for identity in self.permanent_identities:
            if not isinstance(identity, (tuple, list)) or len(identity) != 3:
                raise ValueError("invalid_native_permanent_identity")
            relative_path, device, inode = identity
            _identity(relative_path)
            path = PurePosixPath(relative_path)
            if path.is_absolute() or str(path) != relative_path or ".." in path.parts or "\\" in relative_path or relative_path == ".":
                raise ValueError("invalid_native_relative_path")
            _integer(device)
            _integer(inode, 1)
            identities.append((relative_path, device, inode))
        if len({identity[0] for identity in identities}) != len(identities):
            raise ValueError("invalid_native_permanent_identities")
        object.__setattr__(self, "permanent_identities", tuple(identities))


def native_authority_snapshot_json(authority: NativeStorageAuthority) -> str:
    """Serialize every immutable field in the established snapshot encoding."""
    if not isinstance(authority, NativeStorageAuthority):
        raise ValueError("invalid_native_storage_authority")
    payload = asdict(authority)
    payload["root"] = str(authority.root)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def native_authority_snapshot_digest(authority: NativeStorageAuthority) -> str:
    """Hash canonical UTF-8 without filesystem access."""
    return hashlib.sha256(native_authority_snapshot_json(authority).encode("utf-8")).hexdigest()


def managed_native_root(user_id: int) -> Path:
    """Derive the configured user root without creating directories."""
    _integer(user_id, 1)
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    return DatabasePaths.resolve_user_base_directory(user_id) / "chat_assets"


@dataclass(frozen=True)
class NativeCatalogDescriptor:
    """Credential-free inventory routing for a trusted Chat catalog."""

    catalog_identity: str
    backend: Literal["sqlite", "postgres"]
    owner_user_id: int | None
    owner_user_pool_id: str | None

    def __post_init__(self) -> None:
        _identity(self.catalog_identity)
        parsed = urlsplit(self.catalog_identity)
        if self.backend not in ("sqlite", "postgres") or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("invalid_native_catalog")
        if self.backend == "sqlite" and not _canonical_path(self.catalog_identity):
            raise ValueError("invalid_native_catalog")
        if (self.owner_user_id is None) != (self.owner_user_pool_id is None):
            raise ValueError("invalid_native_catalog_owner")
        if self.owner_user_id is not None:
            _integer(self.owner_user_id, 1)
            _identity(self.owner_user_pool_id)
