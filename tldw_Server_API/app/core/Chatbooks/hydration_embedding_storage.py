"""Guarded verification and metadata settlement for retained OpenWebUI vectors."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.Chat.native_storage_provisioning import _PinnedTree, _qualified_filesystem, _require_owned
from tldw_Server_API.app.core.DB_Management.chroma_existing_state import (
    ExistingSnapshot,
    chroma_catalog_identity,
    media_embedding_revisions,
    read_media_embedding_metadata,
    require_no_chroma_sidecars,
)
from tldw_Server_API.app.core.DB_Management.chroma_hydration_metadata import (
    has_chroma_hydration_provenance,
    projected_media_metadata,
    settle_chroma_hydration_metadata,
)
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.repositories.hydration_media_cleanup import (
    RETAINED,
)
from tldw_Server_API.app.core.DB_Management.media_vector_publication import (
    MediaPublication,
    publication_journal_identity,
    read_settled_media_publications,
)
from tldw_Server_API.app.core.testing import env_flag_enabled, is_truthy

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Embeddings.chroma_storage import ExistingClient


def _unqualified() -> ChromaStorageError:
    return ChromaStorageError("hydration_embedding_unqualified", retryable=False)


def _catalog_identity(path: Path) -> tuple[int, ...] | None:
    """Distinguish proved absence from an incomplete native store."""
    require_no_chroma_sidecars(path)
    try:
        return chroma_catalog_identity(path, require_single_link=True)
    except FileNotFoundError:
        try:
            with os.scandir(path) as entries:
                if next(entries, None) is not None:
                    raise _unqualified()
        except FileNotFoundError:
            pass
        return None


def _journal_identity(path: Path) -> tuple[int, int] | None:
    try:
        return publication_journal_identity(path)
    except FileNotFoundError:
        return None


@dataclass
class HydrationEmbeddingAudit:
    """An existing Chroma catalog and publication receipts under the owner's storage lock."""

    owner: str
    path: Path
    client: ExistingClient | None
    snapshot: ExistingSnapshot | None
    journal: tuple[int, int] | None
    published: dict[int, MediaPublication]

    def recheck(self) -> None:
        """Require that the configured catalog and private journal still match."""
        path = DatabasePaths.resolve_user_chroma_directory(self.owner)
        if (
            path != self.path
            or _catalog_identity(path) != (self.snapshot.identity if self.snapshot is not None else None)
            or _journal_identity(path) != self.journal
        ):
            raise _unqualified()

    def has_media_projection(self, media_id: int) -> bool:
        """Look for native output even when the Media readiness write has not committed."""
        self.recheck()
        publication = self.published.get(media_id)
        if publication is not None and publication.count > 0:
            return True
        if self.snapshot is None:
            return False
        state = self.snapshot.collections.get(f"user_{self.owner}_media_embeddings")
        return state is not None and bool(read_media_embedding_metadata(self.snapshot, state, media_id))

    def projection_digest(self, media_id: int) -> str:
        """Bind the complete current media projection without modifying its vectors."""
        return self.projection_digests(media_id)[0]

    def projection_digests(self, media_id: int, provenance: set[str] | None = None) -> tuple[str, str]:
        """Read the exact current and expected sanitized projection digests."""
        self.recheck()
        if self.snapshot is None or self.client is None:
            raise _unqualified()
        name = f"user_{self.owner}_media_embeddings"
        state = self.snapshot.collections.get(name)
        publication = self.published.get(media_id)
        if (
            state is None or state.dimension is None or publication is None
            or publication.collection_id != state.collection_id or publication.revisions is None
        ):
            raise _unqualified()
        count = publication.count
        budget = self.snapshot.budget
        if not 0 < count <= budget.limits.returned_components // state.dimension:
            raise _unqualified()
        revisions = media_embedding_revisions(self.path, state.collection_id, media_id, count, budget=budget)
        if revisions != publication.revisions:
            raise _unqualified()
        prefix = f"media_{media_id}_chunk_"
        ids = [f"{prefix}{index}" for index in range(count)]
        metadata = read_media_embedding_metadata(self.snapshot, state, media_id)
        expected_ids = set(ids)
        if {row[0] for row in metadata} != expected_ids or {
            tuple(row) for row in metadata if row[1] == "media_id"
        } != {(key, "media_id", str(media_id), None, None, None, "scalar") for key in ids}:
            raise _unqualified()
        result = self.client.get_collection(name).get(ids=ids, include=["embeddings"])
        if len(result["ids"]) != count or set(result["ids"]) != expected_ids or result["embeddings"] is None:
            raise _unqualified()
        vectors = sorted(
            (key, [float(value) for value in vector])
            for key, vector in zip(result["ids"], result["embeddings"], strict=True)
        )
        if any(len(vector) != state.dimension or not all(map(math.isfinite, vector)) for _, vector in vectors):
            raise _unqualified()
        self.recheck()

        def digest(fields: list[tuple]) -> str:
            return hashlib.sha256(execution_json([
                self.snapshot.identity, self.journal, state.collection_id, publication.generation, revisions, fields, vectors,
            ]).encode("utf-8")).hexdigest()

        current = digest(metadata)
        return current, digest(projected_media_metadata(metadata, provenance)) if provenance else current

    def settle_provenance(self, provenance: set[str]) -> bool:
        """Clear qualified copies after the caller checks the closed owner receipt."""
        self.recheck()
        if (
            self.snapshot is None or self.client is None
            or not has_chroma_hydration_provenance(self.snapshot, provenance)
        ):
            return False
        self.client.session.quiesce_existing_sdk()
        self.recheck()
        with ExitStack() as stack:
            tree = _PinnedTree(stack, self.path)
            _qualified_filesystem(self.path, tree.parent)
            root = _require_owned(tree.parent, directory=True)
            file = tree.open_file(tree.parent, "chroma.sqlite3")
            bound = (*self.snapshot.identity, self.journal)

            def recheck() -> None:
                tree.recheck()
                info = _require_owned(file.fileno(), directory=False)
                owner_path = DatabasePaths.resolve_user_chroma_directory(self.owner)
                if (
                    info.st_dev != root.st_dev or owner_path != self.path
                    or (root.st_dev, root.st_ino, info.st_dev, info.st_ino, _journal_identity(self.path)) != bound
                ):
                    raise _unqualified()

            recheck()
            settle_chroma_hydration_metadata(self.snapshot, provenance, recheck=recheck)
        self.recheck()
        self.snapshot = self.client.validated_snapshot()
        return True

    def verify_provenance(self, provenance: set[str]) -> Callable[[], None]:
        """Check live and replayable metadata in the complete configured owner catalog."""
        self.recheck()
        if self.snapshot is None:
            return self.recheck
        stamp = self._catalog_stamp()
        if has_chroma_hydration_provenance(self.snapshot, provenance):
            raise ChromaStorageError("hydration_embedding_metadata_retained", retryable=False)

        def recheck() -> None:
            self.recheck()
            if self._catalog_stamp() != stamp:
                raise _unqualified()

        recheck()
        return recheck

    def _catalog_stamp(self) -> tuple[int, int, int]:
        # The embedding reader can have an SDK lifetime. Bind the catalog
        # version from the subsequent metadata scan through the local commit.
        info = (self.path / "chroma.sqlite3").lstat()
        return info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def guard_hydration_embeddings(owner: str, media_ids: tuple[int, ...]) -> Iterator[HydrationEmbeddingAudit]:
    """Keep the existing native Chroma storage session held before taking MediaDB."""
    from tldw_Server_API.app.core.Embeddings.chroma_storage import ExistingClient
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import _storage_session_for_path
    from tldw_Server_API.app.core.Embeddings.media_embeddings import _user_embedding_config

    try:
        config = _user_embedding_config()
        settings = config.get("chroma_client_settings", {})
        root = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=config["USER_DB_BASE_DIR"])
        if (
            root != DatabasePaths.resolve_user_chroma_directory(owner)
            or str(settings.get("backend", "persistent")).lower() != "persistent"
            or any(is_truthy(str(settings.get(flag, "")).strip()) for flag in ("use_in_memory_stub", "allow_stub_fallback"))
            or env_flag_enabled("CHROMADB_FORCE_STUB")
        ):
            raise _unqualified()
        with _storage_session_for_path(root, settings) as session:
            journal = _journal_identity(root)
            published = {}
            if journal is not None:
                identity, published = read_settled_media_publications(root, media_ids)
                if identity != journal:
                    raise _unqualified()
            catalog = _catalog_identity(root)
            client = ExistingClient(session) if catalog is not None else None
            snapshot = client.validated_snapshot() if client is not None else None
            audit = HydrationEmbeddingAudit(owner, root, client, snapshot, journal, published)
            audit.recheck()
            yield audit
    except (ChromaStorageError, OSError, sqlite3.Error, RecursionError) as exc:
        raise ValueError(RETAINED) from exc
