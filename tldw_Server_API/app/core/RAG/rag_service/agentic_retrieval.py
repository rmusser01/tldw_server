"""Apply one retrieval scope to agentic evidence and secondary lookups."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .database_retrievers import MultiDatabaseRetriever, RetrievalConfig, _normalize_plan_sources
from .request_resolution import ResolvedRAGRequest
from .retrieval_executor import execute_retrieval_phase
from .retrieval_plan import RetrievalPlan
from .types import DataSource, Document


@dataclass(frozen=True, slots=True)
class AgenticRetrievalScope:
    """Keep source and parent restrictions together when narrowing a plan."""

    plan: RetrievalPlan
    sources: frozenset[DataSource]
    media_ids: frozenset[str] | None
    note_ids: frozenset[str] | None

    @classmethod
    def resolve(cls, request: ResolvedRAGRequest, plan: RetrievalPlan) -> AgenticRetrievalScope:
        """Skip explicitly empty selections before a backend can treat them as unrestricted."""
        payload = request.payload or {}
        media = payload.get("include_media_ids")
        notes = payload.get("include_note_ids")
        media_ids = None if media is None else frozenset(str(i) for i in media if str(i).isdecimal() and int(i) > 0)
        note_ids = None if notes is None else frozenset(str(i).strip() for i in notes if i and str(i).strip())
        excluded = set()
        if media_ids is not None and not media_ids:
            excluded.add("media_db")
        if note_ids is not None and not note_ids:
            excluded.add("notes")
        if excluded:
            plan = replace(plan, sources=tuple(source for source in plan.sources if source not in excluded))
        return cls(plan, frozenset(_normalize_plan_sources(plan)), media_ids, note_ids)

    @property
    def allows_media(self) -> bool:
        """Return whether a media-only fallback or retry is permitted."""
        return DataSource.MEDIA_DB in self.sources

    def accepts(self, doc: Document, *, media_only: bool = False) -> bool:
        """Check parent IDs rather than mistaking a chunk ID for its source ID."""
        if media_only and doc.source != DataSource.MEDIA_DB:
            return False
        if doc.source not in self.sources:
            return False
        metadata = doc.metadata or {}
        parent = doc.source_document_id or doc.parent_id or doc.id
        if doc.source == DataSource.MEDIA_DB and self.media_ids is not None:
            return str(metadata.get("media_id", parent)) in self.media_ids
        if doc.source == DataSource.NOTES and self.note_ids is not None:
            return str(metadata.get("note_id", str(parent).removeprefix("note_"))) in self.note_ids
        return True

    async def retrieve(
        self,
        request: ResolvedRAGRequest,
        retriever: MultiDatabaseRetriever,
        config: RetrievalConfig,
        *,
        source_failures: set[DataSource] | None = None,
        numeric_query: str | None = None,
    ) -> list[Document]:
        """Keep numeric lookups within the same owner, collections, mode and ID limits."""
        plan = self.plan
        if not self.sources:
            return []
        if numeric_query is not None:
            if not self.allows_media:
                return []
            limit = min(10, config.max_results)
            plan = replace(plan, query=numeric_query, sources=("media_db",), top_k=limit)
            config = replace(config, max_results=limit)
        evidence = await execute_retrieval_phase(
            resolved_request=request,
            retrieval_plan=plan,
            retriever=retriever,
            retrieval_config=config,
            allowed_media_ids=(request.payload or {}).get("include_media_ids"),
            allowed_note_ids=(request.payload or {}).get("include_note_ids"),
            source_failures=source_failures,
        )
        return [doc for doc in evidence.documents if self.accepts(doc, media_only=numeric_query is not None)]
