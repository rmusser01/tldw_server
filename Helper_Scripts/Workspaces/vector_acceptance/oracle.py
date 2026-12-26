"""Prove recipient-scoped retrieval or simulate physical vector loss in a private UAT store."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class OracleError(Exception):
    """Only constant, public failure reasons belong here."""


def require(condition: object, reason: str) -> None:
    """Keep checks active even under optimized Python."""
    if not condition:
        raise OracleError(reason)


def read_private(path: Path) -> dict[str, Any]:
    """Reject shared and redirected fixture or backup files."""
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and info.st_nlink == 1
        and stat.S_IMODE(info.st_mode) == 0o600,
        "invalid private file",
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise OracleError("invalid private object")
    return data


def write_private(path: Path, data: dict[str, Any]) -> None:
    """Never overwrite a previous generation record or outstanding backup."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        json.dump(data, out, allow_nan=False)


def fixture() -> tuple[Path, dict[str, Any]]:
    """Require the controller's private run directory before importing the backend."""
    root = Path(os.environ["TLDW_VECTOR_UAT_DIR"])
    require(root.is_absolute() and not root.is_symlink(), "invalid run directory")
    root = root.resolve(strict=True)
    info = root.stat()
    require(
        root.is_dir() and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700,
        "run directory is not private",
    )
    sentinel = (root / ".vector-uat").lstat()
    require(stat.S_ISREG(sentinel.st_mode) and sentinel.st_uid == os.getuid(), "invalid sentinel")
    data = read_private(root / "fixture.json")
    users = [data[role]["id"] for role in ("owner", "recipient", "outsider")]
    ids = [data[key] for key in ("media_id", "original_id", "sibling_id")]
    require(all(type(i) is int and i > 0 for i in users + ids), "invalid fixture ids")
    require(len(set(users)) == 3 and data["media_id"] != data["sibling_id"], "ambiguous scope")
    require(data["query"].strip() and data["marker"].strip(), "missing probe")
    return root, data


def check_route() -> None:
    """Only the controller's local embedding deployment may see a query."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config
    from tldw_Server_API.app.core.Embeddings.provider_resolution import embedding_call_target

    endpoint = os.environ["TLDW_VECTOR_UAT_EMBED"]
    port = urlsplit(endpoint).port
    require(port and endpoint == f"http://127.0.0.1:{port}/v1/embeddings", "invalid local endpoint")
    qualified = f"local_api:{MODEL}"
    provider, model, _, url = embedding_call_target(get_embedding_config(), qualified)
    require((provider, model, url) == ("local_api", qualified, endpoint), "unexpected embedding route")


def target_rows(collection: Any, mid: int) -> dict[str, Any]:
    """Read back the exact native documents, metadata and float32 vectors, keyed by ID."""
    rows = collection.get(where={"media_id": str(mid)}, include=["documents", "embeddings", "metadatas"])
    if not rows["ids"]:
        return {}
    return {
        key: [doc, meta, list(map(float, vector))]
        for key, doc, meta, vector in zip(
            rows["ids"], rows["documents"], rows["metadatas"], rows["embeddings"], strict=True
        )
    }


def physical_check(mode: str, root: Path, store: Any, chroma: Path, mid: int, proof: Any, snapshot: Any) -> None:
    """Simulate physical loss only; leave the publication journal and all other rows intact."""
    from chromadb.errors import NotFoundError

    from tldw_Server_API.app.core.DB_Management.media_vector_publication import media_embedding_collection
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    owner = str(store.config.user_id)
    with ChromaDBManager.existing_media_writer(owner, store._embedding_config()) as manager:
        if manager is None:
            require(mode == "miss" and proof is None, "missing store")
            return
        with manager.storage_access():
            require(
                manager.is_persistent
                and manager.user_chroma_path.resolve() == chroma
                and Path(manager.client.get_settings().persist_directory).resolve() == chroma,
                "wrong persistent store",
            )
            try:
                collection = manager.get_existing_collection_strict(media_embedding_collection(owner))
            except NotFoundError:
                require(mode == "miss" and proof is None, "missing collection")
                return
            rows = target_rows(collection, mid)
            if mode == "miss":
                require(not rows, "vectors still present")
                return

            require(str(collection.id) == proof.collection_id, "wrong collection")
            backup = root / "oracle-vectors.json"
            identity = [owner, mid, proof.generation, proof.collection_id, proof.job_uuid]
            if mode == "restore":
                require(not rows, "refusing to overwrite vectors")
                saved = read_private(backup)
                require(saved["identity"] == identity, "stale backup")
                rows = saved["rows"]

            keys = [f"media_{mid}_chunk_{i}" for i in range(proof.chunks)]
            require(set(rows) == set(keys), "unexpected vector ids")
            for i, (key, chunk) in enumerate(zip(keys, snapshot.chunks, strict=True)):
                doc, meta, vector = rows[key]
                require(
                    doc == chunk.text
                    and len(vector) == 384
                    and meta
                    == {
                        "media_id": str(mid),
                        "chunk_index": i,
                        "chunk_id": chunk.id,
                        "kind": "chunk",
                        "embedding_model": MODEL,
                        "embedding_provider": "local_api",
                    },
                    "unexpected vector data",
                )

            if mode == "hide":
                require(proof.valid, "not a verified generation")
                write_private(backup, {"identity": identity, "rows": rows})
                collection.delete(ids=keys)
                require(not target_rows(collection, mid), "removal incomplete")
            else:
                require(not collection.get(ids=keys, include=[])["ids"], "occupied vector ids")
                collection.add(
                    ids=keys,
                    documents=[rows[k][0] for k in keys],
                    metadatas=[rows[k][1] for k in keys],
                    embeddings=[rows[k][2] for k in keys],
                )
                require(target_rows(collection, mid) == rows, "restore mismatch")
                backup.unlink()


async def probe(mode: str, root: Path, data: dict[str, Any], db: Any, chroma: Path) -> dict[str, Any]:
    """Compare independently scoped FTS and vector-only retrieval against the same media."""
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.DB_Management.media_db.api import read_vector_snapshot
    from tldw_Server_API.app.core.DB_Management.media_vector_publication import read_publication_state
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as retrieval

    owner = str(data["recipient"]["id"])
    mid = data["media_id"]
    include_media_ids = [mid]
    selection = retrieval.VectorSelection()
    config = retrieval.RetrievalConfig(workspace_vector_scope=True, vector_selection=selection)
    retriever = retrieval.MediaDBRetriever(None, config=config, user_id=owner, media_db=db)
    store = retriever.vector_store
    require(
        isinstance(store, retrieval.ChromaDBAdapter) and str(store.config.user_id) == owner,
        "recipient Chroma adapter required",
    )
    base = store._embedding_config()["USER_DB_BASE_DIR"]
    require(Path(base).resolve() == chroma.parent.parent, "wrong adapter root")
    query, marker = data["query"], data["marker"]
    lexical = await retriever.retrieve_hybrid(query, alpha=0, allowed_media_ids=include_media_ids)
    require(
        lexical
        and all(str(d.id) == str(mid) and d.metadata["retrieval_mode"] == "fts" for d in lexical)
        and any(marker in d.content for d in lexical),
        "scoped FTS control failed",
    )

    heads, evidence, _ = read_publication_state(owner, include_media_ids, base=base)
    proof = evidence.get(mid)
    snapshot = read_vector_snapshot(db, mid)
    if proof is None:
        require(mode in ("miss", "hit") and mid not in heads, "missing publication receipt")
    else:
        require(
            (proof.provider, proof.model, proof.dimensions) == ("local_api", MODEL, 384)
            and proof.media_uuid == snapshot.media_uuid
            and proof.input_revision == snapshot.input_revision
            and proof.chunks == len(snapshot.chunks),
            "wrong recipient publication",
        )

    report = {
        "oracle": mode,
        "recipient_id": int(owner),
        "include_media_ids": include_media_ids,
        "fts": True,
        "generation": proof.generation if proof else None,
    }
    initial = root / "oracle-generation.json"
    if mode in ("hide", "restore"):
        require(
            read_private(initial) == {"recipient": owner, "media": mid, "generation": proof.generation},
            "not the initial generation",
        )
        physical_check(mode, root, store, chroma, mid, proof, snapshot)
        return report

    check_route()
    retrieval.clear_query_embedding_cache()
    try:
        # The API loads provider policy at startup; without it, the query is refused before it is sent.
        async with standalone_llm_provider_overrides():
            # alpha=1 passes allow_fts_fallback=False internally; alpha=0 above is an independent call.
            docs = await retriever.retrieve_hybrid(query, alpha=1, allowed_media_ids=include_media_ids)
    finally:
        await reset_db_pool()
    report["vector_hits"] = len(docs)
    if mode == "miss":
        require(not docs, "unexpected vector hit")
        physical_check(mode, root, store, chroma, mid, proof, snapshot)
        return report

    pinned = selection.snapshot
    require(
        docs
        and proof
        and proof.valid
        and pinned
        and not selection.invalidated
        and pinned.owner == owner
        and pinned.allowed_ids == (mid,)
        and pinned.generations == (proof,),
        "missing scoped vector hit",
    )
    for doc in docs:
        meta = doc.metadata
        require(
            str(doc.id) == meta["media_id"] == str(mid)
            and meta["retrieval_mode"] == "vector"
            and meta["kind"] == "chunk"
            and meta["embedding_provider"] == proof.provider
            and meta["embedding_model"] == proof.model,
            "unexpected vector provenance",
        )
        chunk = snapshot.chunks[meta["chunk_index"]]
        require(meta["chunk_id"] == chunk.id and doc.content == chunk.text, "wrong recipient chunk")
    require(any(marker in doc.content for doc in docs), "missing vector marker")
    report["retrieval_mode"] = "vector"
    current = {"recipient": owner, "media": mid, "generation": proof.generation}
    if mode == "rebuilt":
        first = read_private(initial)
        require(
            first["recipient"] == owner and first["media"] == mid and proof.generation > first["generation"],
            "expected a new generation",
        )
    elif initial.exists():
        require(read_private(initial) == current, "generation changed")
    else:
        write_private(initial, current)
    return report


def run(mode: str) -> dict[str, Any]:
    """Resolve both backend roots before opening any recipient store."""
    root, data = fixture()
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Workspaces.vector_publication import _storage

    uid = data["recipient"]["id"]
    owner = str(uid)
    base = DatabasePaths.resolve_user_db_base_dir().resolve(strict=True)
    require(base.is_relative_to(root), "database root outside run")
    chroma = DatabasePaths.resolve_user_chroma_directory(owner).resolve()
    require(
        chroma.parent == base / owner and Path(_storage()["USER_DB_BASE_DIR"]).resolve() == base,
        "unsafe Chroma location",
    )
    media = DatabasePaths.get_media_db_path(owner)
    require(media.resolve(strict=True).parent == chroma.parent and not media.is_symlink(), "unsafe media path")
    for path in chroma.parent.rglob("*"):
        require(not path.is_symlink() and (not path.is_file() or path.stat().st_nlink == 1), "linked recipient storage")
    with scoped_context(user_id=uid), managed_media_database(owner, db_path=str(media), initialize=False) as db:
        require(db.backend_type.name == "SQLITE", "expected SQLite")
        return asyncio.run(probe(mode, root, data, db, chroma))


def main() -> int:
    """Suppress backend output, including native SDK logs and exception payloads."""
    if len(sys.argv) != 2 or sys.argv[1] not in ("miss", "hit", "hide", "restore", "rebuilt"):
        print("usage: oracle.py miss|hit|hide|restore|rebuilt", file=sys.stderr)
        return 2
    with os.fdopen(os.dup(1), "w") as output, open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            print(json.dumps(run(sys.argv[1])), file=output)
            return 0
        except OracleError as exc:
            print(f"oracle failed: {exc}", file=output)
        except Exception as exc:  # noqa: BLE001 - SDK exceptions may include documents or credentials.
            print(f"oracle failed: {type(exc).__name__}", file=output)
        return 1


if __name__ == "__main__":
    sys.exit(main())
