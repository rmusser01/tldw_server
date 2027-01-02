"""
Knowledge Strips for Self-Correcting RAG

This module partitions documents into semantic units (strips) and grades each
strip for relevance. Only relevant strips are passed to generation, improving
answer quality and reducing noise.

Part of the Self-Correcting RAG feature set (Stage 4).
"""

import time
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Optional

from loguru import logger

from tldw_Server_API.app.core.Chat.bounded_daemon import (
    SYNC_ADAPTER_CALL_POOL,
    await_bounded_sync_call,
    await_owned_worker,
)
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls.structured_output import (
    StructuredOutputOptions,
    parse_structured_output,
)
from tldw_Server_API.app.core.Media.page_provenance import page_spans_for_range

from .types import DataSource, Document


@dataclass
class KnowledgeStrip:
    """A semantic unit extracted from a document."""

    doc_id: str
    strip_id: str
    text: str
    start_offset: int
    end_offset: int
    relevance_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class KnowledgeStripsResult:
    """Result of processing documents into knowledge strips."""

    strips: list[KnowledgeStrip]
    documents: list[Document]  # Documents rebuilt from strips
    total_strips: int
    relevant_strips: int
    filtered_strips: int
    avg_relevance: float
    processing_time_ms: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _estimate_tokens(text: str) -> int:
    """Rough token count estimation (words * 1.3)."""
    if not text:
        return 0
    # Simple heuristic: approximately 1.3 tokens per word
    words = len(text.split())
    return int(words * 1.3)


def _split_into_strips(
    text: str,
    strip_size_tokens: int = 100,
) -> list[dict[str, Any]]:
    """
    Split text into semantic strips.

    Uses sentence boundaries to create strips of approximately strip_size_tokens.

    Args:
        text: The text to split
        strip_size_tokens: Target size for each strip in tokens

    Returns:
        List of strip dictionaries with text and its exact start_offset and end_offset in the original
    """
    if not text:
        return []

    import re

    # Split into sentences
    sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
    breaks = [match.span() for match in re.finditer(sentence_pattern, text)]
    sentences = zip([0, *(end for _, end in breaks)], [*(start for start, _ in breaks), len(text)])

    strips: list[dict[str, Any]] = []
    current_strip: list[str] = []
    current_tokens = 0
    current_start = current_end = 0

    for start, end in sentences:
        sentence = text[start:end].strip()
        start += len(text[start:end]) - len(text[start:end].lstrip())
        sentence_tokens = _estimate_tokens(sentence)

        # If adding this sentence would exceed the limit and we have content,
        # finalize the current strip
        if current_tokens + sentence_tokens > strip_size_tokens and current_strip:
            strip_text = ' '.join(current_strip)
            strips.append({
                "text": strip_text,
                "start_offset": current_start,
                "end_offset": current_end,
            })
            current_strip = []
            current_tokens = 0

        # Add sentence to current strip
        if not current_strip:
            current_start = start
        current_strip.append(sentence)
        current_tokens += sentence_tokens
        current_end = start + len(sentence)

    # Don't forget the last strip
    if current_strip:
        strip_text = ' '.join(current_strip)
        strips.append({
            "text": strip_text,
            "start_offset": current_start,
            "end_offset": current_end,
        })

    return strips


def _pages_of_strips(document: Any, strips: list[KnowledgeStrip]) -> Optional[dict[str, Any]]:
    """Name only the pages the strips stand on; None when the passage has at most one page anyway."""
    metadata = getattr(document, "metadata", None) or {}
    spans = metadata.get("page_spans")
    if not isinstance(spans, list) or len(spans) < 2:
        return None
    start = metadata.get("start_char")
    if type(start) is int and metadata.get("end_char") == start + len(document.content):
        spans = [
            span
            for span in spans
            if any(page_spans_for_range([span], start + s.start_offset, start + s.end_offset) for s in strips)
        ]
    else:
        # A page the strip may not stand on is worse than no page.
        spans = []
    return {"page_spans": spans, "page_number": spans[0]["page_number"] if spans else None}


def _score_strip_relevance(
    query: str,
    strip_text: str,
) -> float:
    """
    Score strip relevance using simple keyword matching.

    This is a fast heuristic for when LLM grading is not available.

    Args:
        query: The search query
        strip_text: The strip text

    Returns:
        Relevance score between 0.0 and 1.0
    """
    import re

    # Extract query keywords
    query_words = {
        w.lower() for w in re.findall(r'\b\w+\b', query)
        if len(w) > 2
    }

    # Count keyword matches in strip
    strip_lower = strip_text.lower()
    matches = sum(1 for w in query_words if w in strip_lower)

    if not query_words:
        return 0.5  # Default for empty query

    # Normalize by query word count
    score = min(1.0, matches / len(query_words))

    return score


class KnowledgeStripsProcessor:
    """
    Processes documents into knowledge strips and grades each for relevance.

    Knowledge strips are fine-grained semantic units that are individually
    graded, allowing for more precise filtering than document-level grading.
    """

    def __init__(
        self,
        strip_size_tokens: int = 100,
        min_relevance_score: float = 0.3,
        analyze_fn: Optional[Callable] = None,
        llm_provider: str = "openai",
        llm_model: Optional[str] = None,
        credential_runtime: Any = None,
        credential_handle: Any = None,
    ):
        """
        Initialize the knowledge strips processor.

        Args:
            strip_size_tokens: Target size for each strip in tokens
            min_relevance_score: Minimum relevance score to keep a strip
            analyze_fn: Optional LLM function for grading (uses heuristic if None)
            llm_provider: Effective LLM provider for grading.
            llm_model: Optional effective model override.
            credential_runtime: Optional request-scoped provider credential runtime.
            credential_handle: Pre-resolved provider credentials for the sync analyzer.
        """
        self.strip_size_tokens = strip_size_tokens
        self.min_relevance_score = min_relevance_score
        self._analyze = analyze_fn
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.credential_runtime = credential_runtime
        self.credential_handle = credential_handle
        self._credential_marked = False
        self._llm_unavailable = False

    async def process(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 20,
    ) -> KnowledgeStripsResult:
        """
        Process documents into knowledge strips and filter by relevance.

        Args:
            query: The search query
            documents: Documents to process
            top_k: Maximum number of strips to return

        Returns:
            KnowledgeStripsResult with filtered strips and rebuilt documents
        """
        start_time = time.time()
        self._credential_marked = False
        self._llm_unavailable = False

        if not documents:
            return KnowledgeStripsResult(
                strips=[],
                documents=[],
                total_strips=0,
                relevant_strips=0,
                filtered_strips=0,
                avg_relevance=0.0,
                processing_time_ms=0,
            )

        # Step 1: Extract strips from all documents
        all_strips: list[KnowledgeStrip] = []

        for doc in documents:
            doc_id = getattr(doc, "id", str(uuid.uuid4().hex[:8]))
            content = getattr(doc, "content", "")

            raw_strips = _split_into_strips(content, self.strip_size_tokens)

            for idx, raw_strip in enumerate(raw_strips):
                strip = KnowledgeStrip(
                    doc_id=doc_id,
                    strip_id=f"{doc_id}_strip_{idx}",
                    text=raw_strip["text"],
                    start_offset=raw_strip["start_offset"],
                    end_offset=raw_strip["end_offset"],
                    relevance_score=0.0,
                    metadata={
                        "doc_source": str(getattr(doc, "source", DataSource.MEDIA_DB)),
                        "doc_score": getattr(doc, "score", 0.0),
                        "strip_index": idx,
                    },
                )
                all_strips.append(strip)

        total_strips = len(all_strips)

        if not all_strips:
            return KnowledgeStripsResult(
                strips=[],
                documents=[],
                total_strips=0,
                relevant_strips=0,
                filtered_strips=0,
                avg_relevance=0.0,
                processing_time_ms=int((time.time() - start_time) * 1000),
            )

        # Step 2: Score each strip for relevance
        try:
            if self._analyze:
                if self.credential_runtime is not None and self.credential_handle is None:
                    try:
                        self.credential_handle = await self.credential_runtime.resolve(
                            self.llm_provider,
                            model=self.llm_model,
                        )
                        if self.credential_handle is None:
                            raise RuntimeError("provider unavailable")
                    except Exception:
                        logger.warning("LLM strip grading credentials unavailable")
                        self._llm_unavailable = True
                        all_strips = self._score_strips_heuristic(query, all_strips)
                    else:
                        all_strips = await self._score_strips_llm(query, all_strips)
                else:
                    all_strips = await self._score_strips_llm(query, all_strips)
            else:
                # Use heuristic scoring
                all_strips = self._score_strips_heuristic(query, all_strips)
        except LLMPolicyRefusal:
            # Moderation refused the grading call: the stage is skipped, the documents stay as they were, and no
            # heuristic grade stands in for the model's.
            return KnowledgeStripsResult(
                strips=[],
                documents=list(documents),
                total_strips=total_strips,
                relevant_strips=0,
                filtered_strips=0,
                avg_relevance=0.0,
                processing_time_ms=int((time.time() - start_time) * 1000),
                metadata={
                    "strip_size_tokens": self.strip_size_tokens,
                    "verification_available": False,
                    "failure_code": "llm_policy_refused",
                },
            )

        # Step 3: Filter by minimum relevance
        relevant_strips = [
            s for s in all_strips
            if s.relevance_score >= self.min_relevance_score
        ]

        # Sort by relevance and take top_k
        relevant_strips.sort(key=lambda s: s.relevance_score, reverse=True)
        filtered_strips = relevant_strips[:top_k]

        # Step 4: Rebuild documents from filtered strips
        rebuilt_docs = self._rebuild_documents(filtered_strips, documents)

        # Compute metrics
        avg_relevance = (
            sum(s.relevance_score for s in filtered_strips) / len(filtered_strips)
            if filtered_strips else 0.0
        )

        processing_time_ms = int((time.time() - start_time) * 1000)

        return KnowledgeStripsResult(
            strips=filtered_strips,
            documents=rebuilt_docs,
            total_strips=total_strips,
            relevant_strips=len(relevant_strips),
            filtered_strips=len(filtered_strips),
            avg_relevance=avg_relevance,
            processing_time_ms=processing_time_ms,
            metadata={
                "strip_size_tokens": self.strip_size_tokens,
                "min_relevance_score": self.min_relevance_score,
                "top_k": top_k,
                **(
                    {
                        "verification_available": not self._llm_unavailable,
                        **(
                            {"failure_code": "provider_unavailable"}
                            if self._llm_unavailable
                            else {}
                        ),
                    }
                    if self.credential_runtime is not None
                    else {}
                ),
            },
        )

    def _score_strips_heuristic(
        self,
        query: str,
        strips: list[KnowledgeStrip],
    ) -> list[KnowledgeStrip]:
        """Score strips using keyword matching heuristic."""
        for strip in strips:
            strip.relevance_score = _score_strip_relevance(query, strip.text)
        return strips

    async def _score_strips_llm(
        self,
        query: str,
        strips: list[KnowledgeStrip],
    ) -> list[KnowledgeStrip]:
        """
        Score strips using LLM-based grading.

        Uses batch processing for efficiency.
        """
        analyze_fn = self._analyze
        if analyze_fn is None:
            return self._score_strips_heuristic(query, strips)

        # Process in small batches
        batch_size = 5

        for i in range(0, len(strips), batch_size):
            batch = strips[i:i + batch_size]

            # Build batch prompt
            strips_text = "\n".join([
                f"[Strip {idx + 1}]: {s.text[:500]}"
                for idx, s in enumerate(batch)
            ])

            prompt = f"""Rate the relevance of each text strip to the query on a scale of 0.0 to 1.0.

Query: {query}

Strips:
{strips_text}

For each strip, provide a JSON object with:
- "strip_num": the strip number (1-{len(batch)})
- "relevance": score from 0.0 to 1.0

Respond with a JSON array of objects.
            JSON:"""

            try:
                if self.credential_handle is None and self.llm_model is None:
                    _call_analyzer = partial(
                        analyze_fn,
                        "openai",
                        "",
                        prompt,
                        None,
                        "You are a relevance grader. Output valid JSON only.",
                        0.1,
                    )
                else:
                    call_kwargs: dict[str, Any] = {}
                    if self.llm_model is not None:
                        call_kwargs["model_override"] = self.llm_model
                    if self.credential_handle is not None:
                        call_kwargs.update(
                            app_config=self.credential_handle.app_config,
                            credentials_resolved=True,
                            provider_credentials=self.credential_handle,
                            raise_on_error=True,
                        )

                    _call_analyzer = partial(
                        analyze_fn,
                        self.llm_provider,
                        prompt,
                        None,
                        (
                            self.credential_handle.api_key
                            if self.credential_handle is not None
                            else None
                        ),
                        "You are a relevance grader. Output valid JSON only.",
                        0.1,
                        **call_kwargs,
                    )

                async def _call_and_mark(
                    analyzer: Callable[[], Any],
                ) -> Any:
                    raw = await await_bounded_sync_call(
                        analyzer,
                        pool=SYNC_ADAPTER_CALL_POOL,
                        exhaustion_message=(
                            "Knowledge strips adapter capacity is exhausted"
                        ),
                    )
                    if (
                        self.credential_handle is not None
                        and isinstance(raw, str)
                        and raw.startswith("Error:")
                    ):
                        raise RuntimeError("provider unavailable")
                    if (
                        self.credential_handle is not None
                        and not self._credential_marked
                    ):
                        await self.credential_runtime.mark_used(
                            self.credential_handle
                        )
                        self._credential_marked = True
                    return raw

                operation = _call_and_mark(_call_analyzer)
                raw_response = (
                    await await_owned_worker(operation)
                    if self.credential_handle is not None
                    else await operation
                )

                # Parse response
                scores_payload = parse_structured_output(
                    str(raw_response),
                    options=StructuredOutputOptions(parse_mode="lenient", strip_think_tags=True),
                )
                score_items: list[Any] = []
                if isinstance(scores_payload, list):
                    score_items = scores_payload
                elif isinstance(scores_payload, dict):
                    wrapped_scores = scores_payload.get("scores")
                    if isinstance(wrapped_scores, list):
                        score_items = wrapped_scores
                for score_obj in score_items:
                    if not isinstance(score_obj, dict):
                        continue
                    strip_num = score_obj.get("strip_num", 0) - 1
                    relevance = float(score_obj.get("relevance", 0.0))
                    if 0 <= strip_num < len(batch):
                        batch[strip_num].relevance_score = min(1.0, max(0.0, relevance))

            except LLMPolicyRefusal:
                raise
            except Exception:
                logger.warning("LLM strip scoring failed, falling back to heuristic")
                if self.credential_runtime is not None:
                    self._llm_unavailable = True
                # Fall back to heuristic for this batch
                for strip in batch:
                    strip.relevance_score = _score_strip_relevance(query, strip.text)

        return strips

    def _rebuild_documents(
        self,
        strips: list[KnowledgeStrip],
        original_docs: list[Document],
    ) -> list[Document]:
        """
        Rebuild documents from filtered strips.

        Groups strips by original document and creates new Document objects
        containing only the relevant strips.
        """
        from collections import defaultdict

        # Group strips by doc_id
        doc_strips: dict[str, list[KnowledgeStrip]] = defaultdict(list)
        for strip in strips:
            doc_strips[strip.doc_id].append(strip)

        # Create a lookup for original documents
        doc_lookup = {getattr(d, "id", None): d for d in original_docs}

        rebuilt_docs = []

        for doc_id, doc_strip_list in doc_strips.items():
            # Sort strips by offset to maintain order
            doc_strip_list.sort(key=lambda s: s.start_offset)

            # Combine strip texts
            combined_content = "\n\n".join([s.text for s in doc_strip_list])

            # Get original document metadata
            original_doc = doc_lookup.get(doc_id)
            original_metadata = getattr(original_doc, "metadata", {}) if original_doc else {}
            original_source = getattr(original_doc, "source", DataSource.MEDIA_DB) if original_doc else DataSource.MEDIA_DB

            # Calculate combined score (average of strip scores)
            avg_score = sum(s.relevance_score for s in doc_strip_list) / len(doc_strip_list)
            pages = _pages_of_strips(original_doc, doc_strip_list)

            # Create new document with filtered content
            rebuilt_doc = Document(
                id=f"{doc_id}_filtered",
                content=combined_content,
                source=original_source,
                score=avg_score,
                # Cite the selected text under its original source, not the synthetic strip ID.
                source_document_id=getattr(original_doc, "source_document_id", None) or doc_id,
                source_document_metadata=getattr(original_doc, "source_document_metadata", {}),
                page_number=pages["page_number"] if pages else getattr(original_doc, "page_number", None),
                section_title=getattr(original_doc, "section_title", None),
                paragraph_number=getattr(original_doc, "paragraph_number", None),
                chunk_index=getattr(original_doc, "chunk_index", None),
                total_chunks=getattr(original_doc, "total_chunks", None),
                metadata={
                    **original_metadata,
                    **(pages or {}),
                    "original_doc_id": doc_id,
                    "strip_count": len(doc_strip_list),
                    "strip_ids": [s.strip_id for s in doc_strip_list],
                    "filtered_from_knowledge_strips": True,
                },
            )
            rebuilt_docs.append(rebuilt_doc)

        # Sort by score
        rebuilt_docs.sort(key=lambda d: d.score, reverse=True)

        return rebuilt_docs


# Convenience function for pipeline integration
async def process_knowledge_strips(
    query: str,
    documents: list[Document],
    strip_size_tokens: int = 100,
    min_relevance: float = 0.3,
    max_strips: int = 20,
    use_llm_grading: bool = False,
    llm_provider: str = "openai",
    llm_model: Optional[str] = None,
    credential_runtime: Any = None,
) -> tuple[list[Document], dict[str, Any]]:
    """
    Convenience function to process documents into knowledge strips.

    Args:
        query: The search query
        documents: Documents to process
        strip_size_tokens: Target size for each strip
        min_relevance: Minimum relevance score to keep
        max_strips: Maximum strips to return
        use_llm_grading: Whether to use LLM for grading (default: heuristic)
        llm_provider: Effective LLM provider for grading.
        llm_model: Optional effective model override.
        credential_runtime: Optional request-scoped provider credential runtime.

    Returns:
        Tuple of (filtered_documents, metadata)
    """
    analyze_fn = None
    credential_handle = None
    credential_failure = False
    if use_llm_grading:
        try:
            import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as sgl

            if credential_runtime is not None:
                credential_handle = await credential_runtime.resolve(
                    llm_provider,
                    model=llm_model,
                )

            def _analyze(*args, **kwargs):
                return sgl.analyze(*args, **{**kwargs, "llm_surface": "rag.auxiliary"})

            analyze_fn = _analyze
        except ImportError:
            logger.warning("LLM module not available for strip grading")
            credential_failure = credential_runtime is not None
        except Exception:
            logger.warning("LLM strip grading credentials unavailable")
            credential_failure = True

    processor = KnowledgeStripsProcessor(
        strip_size_tokens=strip_size_tokens,
        min_relevance_score=min_relevance,
        analyze_fn=analyze_fn,
        llm_provider=llm_provider,
        llm_model=llm_model,
        credential_runtime=credential_runtime,
        credential_handle=credential_handle,
    )

    result = await processor.process(query, documents, top_k=max_strips)

    metadata: dict[str, Any] = {
        "knowledge_strips_enabled": True,
        "total_strips": result.total_strips,
        "relevant_strips": result.relevant_strips,
        "filtered_strips": result.filtered_strips,
        "avg_relevance": result.avg_relevance,
        "processing_time_ms": result.processing_time_ms,
        "strip_size_tokens": strip_size_tokens,
        "min_relevance": min_relevance,
    }
    if use_llm_grading and credential_runtime is not None:
        unavailable = credential_failure or not result.metadata.get(
            "verification_available",
            analyze_fn is not None,
        )
        metadata["verification_available"] = not unavailable
        if unavailable:
            metadata["failure_code"] = "provider_unavailable"

    if result.metadata.get("failure_code") == "llm_policy_refused":
        metadata.update(verification_available=False, failure_code="llm_policy_refused")

    return result.documents, metadata
