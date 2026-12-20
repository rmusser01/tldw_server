"""Materialize per-attempt candidate indexes from the owning user's selected corpus."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing
from typing import Any
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management import evaluation_corpus
from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_tuning_execution import (
    CandidateIndexPlan,
    effective_search_mode,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

# Word counts and overlap for the two index-affecting V1 presets.
_PRESETS = {"baseline": (256, 32), "compact": (96, 12)}
_BATCH = 64


def _passage_bounds(
    chunker: Any, title: str, body: str, size: int, overlap: int
) -> Iterator[tuple[int | None, int | None]]:
    if not body.strip():
        if title.strip():
            yield None, None
        return
    for chunk in chunker.chunk_text_with_metadata(body, method="words", max_size=size, overlap=overlap):
        yield chunk.metadata.start_char, chunk.metadata.end_char


class CandidateIndex:
    def __init__(
        self, stack: ExitStack, snapshot: sqlite3.Connection, owner: str, preset: str, *, vectors: bool
    ) -> None:
        from tldw_Server_API.app.core.Chunking.chunker import Chunker

        self.owner = owner
        self.fts = stack.enter_context(closing(evaluation_corpus.PassageIndex()))
        self.collection = None
        self.chunk_count = 0
        pending = []
        if vectors:
            import chromadb

            from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config

            self.embedding_config = get_embedding_config()
            client = chromadb.EphemeralClient()
            name = "recipe-" + uuid4().hex
            self.collection = client.create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
            stack.callback(client.delete_collection, name)

        chunker = Chunker()
        size, overlap = _PRESETS[preset]
        for source, record_id, title, body in evaluation_corpus.corpus_records(snapshot):
            for start, end in _passage_bounds(chunker, title, body, size, overlap):
                passage = body[start:end] if start is not None else ""
                number = self.fts.add(title, passage, source, record_id, start, end)
                self.chunk_count += 1
                if self.collection is not None:
                    pending.append((str(number), passage or title))
                    if len(pending) == _BATCH:
                        self._add_vectors(pending)
                        pending.clear()
        if pending:
            self._add_vectors(pending)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        from tldw_Server_API.app.core.Embeddings import provider_runtime

        embeddings = provider_runtime.create_embeddings_batch_for_config_blocking(texts, self.embedding_config)
        if len(embeddings) != len(texts):
            raise ValueError("Candidate index embedding count did not match its input")
        return embeddings

    def _add_vectors(self, pending: list[tuple[str, str]]) -> None:
        ids, texts = zip(*pending, strict=True)
        if self.collection is None:
            raise ValueError("Candidate vector index was not built")
        vectors: list[Sequence[float] | Sequence[int]] = [*self._embed(list(texts))]
        self.collection.add(ids=list(ids), embeddings=vectors)

    async def aretrieve(self, *, owner: str, query: str, mode: str, limit: int, alpha: float) -> list[Document]:
        """Read exclusively from this evaluation's lexical and vector indexes.

        Only the query embedding runs on a worker thread (the embeddings bridge refuses a blocking call on a loop);
        the FTS index, a thread-bound connection, and the ranking stay on the calling thread.
        """
        if owner != self.owner:
            raise ValueError("Retrieval tuning index owner mismatch")
        if not self.chunk_count:
            return []
        wants_vectors = mode == "vector" or (mode == "hybrid" and alpha > 0)
        vector = None
        if wants_vectors and self.collection is not None:
            vector = (await asyncio.to_thread(self._embed, [query]))[0]
        scores: dict[int, float] = {}
        if mode == "fts" or (mode == "hybrid" and alpha < 1):
            for rank, number in enumerate(self.fts.lexical(query, limit), 1):
                scores[number] = (1 - alpha if mode == "hybrid" else 1) / (60 + rank)
        if wants_vectors:
            if self.collection is None or vector is None:
                raise ValueError("Candidate vector index was not built")
            queries: list[Sequence[float] | Sequence[int]] = [vector]
            response = self.collection.query(
                query_embeddings=queries, n_results=min(limit, self.chunk_count), include=[]
            )
            for rank, row_id in enumerate(response["ids"][0], 1):
                number = int(row_id)
                scores[number] = scores.get(number, 0) + (alpha if mode == "hybrid" else 1) / (60 + rank)
        docs = []
        for number in sorted(scores, key=lambda n: (-scores[n], n))[:limit]:
            title, body, source, rid, start, end = self.fts.read(number)
            chunk_id = f"{source}:{rid}:{start}:{end}" if start is not None else f"{source}:{rid}:title"
            metadata = {
                "title": title,
                "source_id": rid,
                "record_id": rid,
                "media_id" if source == "media_db" else "note_id": rid,
                "chunk_id": chunk_id,
                "start": start,
                "end": end,
            }
            docs.append(
                Document(
                    id=chunk_id,
                    source=DataSource(source),
                    content=body or title,
                    score=scores[number],
                    metadata=metadata,
                    start_char=start,
                    end_char=end,
                )
            )
        return docs


class CandidateIndexes:
    """Own one frozen corpus and one populated index per distinct rebuilt signature."""

    def __init__(
        self,
        stack: ExitStack,
        owner: str,
        scope: dict[str, Any],
        candidates: list[dict[str, Any]],
        plans: dict[str, CandidateIndexPlan],
    ) -> None:
        self.stack = stack
        self.owner = owner
        self.scope = dict(scope)
        fields = {"media_db": "media_ids", "notes": "note_ids"}
        self.scope["sources"] = [source for source in scope["sources"] if scope.get(fields[source]) != []]
        self.snapshot: sqlite3.Connection | None = None
        self.indexes: dict[str, CandidateIndex] = {}
        self.vector_keys = {
            plans[c["candidate_id"]].index_key
            for c in candidates
            if effective_search_mode(c["retrieval_config"]) in ("vector", "hybrid")
        }

    def index_for(self, plan: CandidateIndexPlan, candidate: dict[str, Any]) -> CandidateIndex | None:
        if plan.index_key == plan.base_index_key and self.scope["sources"]:
            return None
        if plan.index_key not in self.indexes:
            if self.snapshot is None:
                self.snapshot = self.stack.enter_context(evaluation_corpus.corpus_snapshot())
                evaluation_corpus.freeze_owned_sources(self.snapshot, self.owner, self.scope)
            self.indexes[plan.index_key] = CandidateIndex(
                self.stack,
                self.snapshot,
                self.owner,
                candidate["indexing_config"].get("chunking_preset", "fixed_index")
                if self.scope["sources"]
                else "baseline",
                vectors=bool(self.scope["sources"]) and plan.index_key in self.vector_keys,
            )
        return self.indexes[plan.index_key]
