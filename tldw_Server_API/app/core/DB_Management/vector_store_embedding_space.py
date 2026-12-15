"""Store the provider and model beside vector store names, independently of adapter metadata."""

from contextlib import closing
from typing import NamedTuple

from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as meta


class EmbeddingSpace(NamedTuple):
    """The concrete provider and model used for all automatic embedding in a store."""

    provider: str
    model: str


def store_space(owner: str, store_id: str, candidate: EmbeddingSpace | None = None) -> EmbeddingSpace | None:
    """Return the first committed choice, including when two callers initialize a legacy store."""
    with closing(meta._connect(owner)) as conn, conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vector_store_spaces'"
        ).fetchone():
            if candidate is None:
                return None
            meta.init_meta_db(owner)
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS vector_store_spaces "
                "(id TEXT PRIMARY KEY, provider TEXT NOT NULL, model TEXT NOT NULL)"
            )
            # Legacy registry connections do not enable foreign key cascades.
            conn.execute(
                "CREATE TRIGGER IF NOT EXISTS vector_store_space_cleanup AFTER DELETE ON vector_stores "
                "BEGIN DELETE FROM vector_store_spaces WHERE id=old.id; END"
            )
        if candidate is not None:
            conn.execute(
                "INSERT INTO vector_store_spaces (id,provider,model) VALUES (?,?,?) ON CONFLICT(id) DO NOTHING",
                (store_id, candidate.provider, candidate.model),
            )
        row = conn.execute("SELECT provider,model FROM vector_store_spaces WHERE id=?", (store_id,)).fetchone()
        return EmbeddingSpace(*row) if row else None
