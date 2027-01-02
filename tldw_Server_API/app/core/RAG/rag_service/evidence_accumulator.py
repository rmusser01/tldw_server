"""
Progressive Evidence Accumulator for RAG queries.

This module provides iterative evidence gathering with multiple retrieval
rounds until evidence is sufficient or budget is exhausted.

Design:
- Wraps existing retrieval with iterative refinement
- Max 3 rounds (configurable) to bound latency
- LLM assesses evidence gaps and generates follow-up queries
- Deduplicates and merges results across rounds
"""

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from loguru import logger

from .types import Document


@dataclass
class AccumulationRound:
    """Results from a single accumulation round."""
    round_number: int
    query: str
    documents: list[Document]
    duration_sec: float
    gap_queries: list[str] = field(default_factory=list)


@dataclass
class AccumulationResult:
    """Complete result from evidence accumulation."""
    query: str
    documents: list[Document]
    rounds: list[AccumulationRound]
    total_rounds: int
    is_sufficient: bool
    sufficiency_reason: str
    total_duration_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _compute_document_hash(doc: Document) -> str:
    """Compute a hash for document deduplication."""
    content = doc.content or ""
    doc_id = doc.id or ""
    return hashlib.sha256(f"{doc_id}:{content[:500]}".encode()).hexdigest()[:16]


def _parse_gap_assessment(response: str) -> Optional[tuple[bool, str, list[str]]]:
    """Parse the required assessment sections, returning None for incomplete output."""
    response = "\n".join(line.strip() for line in response.splitlines())
    status = re.search(r"^STATUS:[ \t]*(SUFFICIENT|INSUFFICIENT)[ \t]*$", response, re.I | re.M)
    reason = re.search(r"^REASON:[ \t]*(.+?)(?=^GAP_QUERIES:|\Z)", response, re.I | re.M | re.S)
    if not status or not reason or not reason.group(1).strip():
        return None

    is_sufficient = status.group(1).upper() == "SUFFICIENT"
    gap_queries = []
    if not is_sufficient:
        gaps = re.search(r"^GAP_QUERIES:(.*)", response, re.I | re.M | re.S)
        if gaps:
            gap_queries = re.findall(r"^[-*][ \t]+(\S.*)$", gaps.group(1), re.M)
        if not gap_queries:
            return None

    return is_sufficient, reason.group(1).strip(), gap_queries


class EvidenceAccumulator:
    """
    Iteratively accumulates evidence through multiple retrieval rounds.

    Uses LLM to assess evidence sufficiency and generate follow-up queries
    to fill gaps. Deduplicates results across rounds.
    """

    def __init__(
        self,
        max_rounds: int = 3,
        min_docs_per_round: int = 3,
        max_docs_total: int = 20,
        sufficiency_threshold: float = 0.8,
        enable_gap_assessment: bool = True,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        credential_runtime: Any = None,
    ):
        """
        Initialize the evidence accumulator.

        Args:
            max_rounds: Maximum number of retrieval rounds
            min_docs_per_round: Minimum documents needed per round to continue
            max_docs_total: Maximum total documents to accumulate
            sufficiency_threshold: Score threshold for considering evidence sufficient
            enable_gap_assessment: Use LLM for gap assessment
            llm_provider: LLM provider for gap assessment
            llm_model: LLM model for gap assessment
            credential_runtime: Optional request-scoped provider credential runtime
        """
        self.max_rounds = max(1, min(max_rounds, 5))  # Cap at 5 rounds
        self.min_docs_per_round = min_docs_per_round
        self.max_docs_total = max_docs_total
        self.sufficiency_threshold = sufficiency_threshold
        self.enable_gap_assessment = enable_gap_assessment
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.credential_runtime = credential_runtime
        self._verification_failure: Optional[str] = None

    def _trust_metadata(self) -> dict[str, Any]:
        """Return bounded provider availability metadata for runtime-bound calls."""
        if self.credential_runtime is None:
            return {}
        metadata: dict[str, Any] = {
            "verification_available": self._verification_failure is None,
        }
        if self._verification_failure:
            metadata["failure_code"] = self._verification_failure
        return metadata

    async def accumulate(
        self,
        query: str,
        initial_results: list[Document],
        retrieval_fn,
        time_budget_sec: Optional[float] = None,
        filter_documents: Optional[Callable[[list[Document]], list[Document] | None]] = None,
    ) -> AccumulationResult:
        """
        Accumulate evidence through iterative retrieval.

        Args:
            query: The original search query
            initial_results: Documents from initial retrieval
            retrieval_fn: Async function to call for additional retrieval
                         Signature: async (query: str, exclude_ids: Set[str]) -> List[Document]
            time_budget_sec: Shared budget in seconds, including the first assessment.
                None means unlimited. A nonpositive value admits no evidence.
            filter_documents: After retrieval, return None for an unchanged selection
                or the surviving evidence on invalidation. Admit replacement text
                before stopping without another assessment.

        Returns:
            Unique documents in retrieval order. When a limit stops accumulation,
            metadata['stop_reason'] is 'time_budget', 'max_docs_total' or
            'media_vector_selection_changed'.
        """
        clock = asyncio.get_running_loop().time
        start_time = clock()
        deadline = None if time_budget_sec is None else start_time + time_budget_sec
        self._verification_failure = None
        documents: list[Document] = []
        seen: set[str] = set()
        rounds = [AccumulationRound(1, query, [], 0.0)]
        is_sufficient = False
        reason = ""
        gap_queries: list[str] = []
        stop_reason: Optional[str] = None

        def limit_reached() -> Optional[str]:
            if len(documents) >= self.max_docs_total:
                return "max_docs_total"
            if deadline is not None and clock() >= deadline:
                return "time_budget"
            return None

        def admit(candidates: list[Document]) -> None:
            for doc in candidates:
                if limit_reached():
                    break
                key = _compute_document_hash(doc)
                if key not in seen:
                    seen.add(key)
                    documents.append(doc)
                    rounds[-1].documents.append(doc)

        admit(initial_results)
        # A single cancellation scope also covers partial rounds. Explicit checks
        # guard synchronous work and coroutines which finish without suspending.
        budget = asyncio.timeout_at(deadline)
        try:
            async with budget:
                while not limit_reached():
                    is_sufficient, reason, gap_queries = await self._assess_evidence(query, documents)
                    if is_sufficient or len(rounds) >= self.max_rounds or limit_reached():
                        break

                    number = len(rounds) + 1
                    queries = gap_queries or [self._generate_variation(query, number)]
                    current = AccumulationRound(number, queries[0], [], 0.0, gap_queries)
                    rounds.append(current)
                    started = clock()
                    try:
                        for gap_query in queries[:3]:
                            if limit_reached():
                                break
                            try:
                                candidates = await retrieval_fn(gap_query, {doc.id for doc in documents})
                                if filter_documents is None:
                                    admit(candidates)
                                    continue
                            except Exception:
                                logger.warning("Retrieval error during evidence accumulation round")
                                if filter_documents is None:
                                    continue
                                candidates = []
                            retained = filter_documents(documents)
                            if retained is not None:
                                # Release both the ID and hash of revoked evidence before
                                # admitting independent text, even with identical content.
                                documents = retained
                                seen = {_compute_document_hash(doc) for doc in documents}
                                for prior in rounds:
                                    prior.documents = [
                                        doc for doc in prior.documents if _compute_document_hash(doc) in seen
                                    ]
                                retained_ids = {doc.id for doc in documents}
                                candidates = [doc for doc in candidates if doc.id not in retained_ids]
                                stop_reason = "media_vector_selection_changed"
                            admit(candidates)
                            if stop_reason:
                                break
                    finally:
                        current.duration_sec = clock() - started
                    if stop_reason or len(current.documents) < self.min_docs_per_round:
                        break
        except TimeoutError:
            if not budget.expired():
                raise

        stop_reason = stop_reason or limit_reached() or ("time_budget" if budget.expired() else None)
        if stop_reason:
            is_sufficient = False
            reason = {
                "max_docs_total": "Document limit reached",
                "time_budget": "Time budget exhausted",
                "media_vector_selection_changed": "Media vector selection changed",
            }[stop_reason]
        return AccumulationResult(
            query=query,
            documents=documents,
            rounds=rounds,
            total_rounds=len(rounds),
            is_sufficient=is_sufficient,
            sufficiency_reason=reason,
            total_duration_sec=clock() - start_time,
            metadata={
                "initial_docs": len(initial_results),
                "final_docs": len(documents),
                "docs_added": len(documents) - len(rounds[0].documents),
                **({"stop_reason": stop_reason} if stop_reason else {}),
                **self._trust_metadata(),
            },
        )

    async def _assess_evidence(
        self,
        query: str,
        documents: list[Document],
    ) -> tuple[bool, str, list[str]]:
        """
        Assess whether the accumulated evidence is sufficient.

        Returns:
            Tuple of (is_sufficient, reason, gap_queries)
        """
        if not documents:
            return False, "No documents retrieved", [query]

        # Heuristic assessment if LLM is disabled
        if not self.enable_gap_assessment:
            return self._heuristic_assessment(query, documents)

        # Build evidence summary for LLM
        evidence_summary = self._build_evidence_summary(documents)

        try:
            response = await self._call_llm_for_assessment(query, evidence_summary)
            assessment = _parse_gap_assessment(response)
            if assessment is not None:
                return assessment
            self._verification_failure = self._verification_failure or "invalid_response"
        except Exception:
            logger.warning("LLM gap assessment failed, using heuristic")
            self._verification_failure = "provider_unavailable"
        return self._heuristic_assessment(query, documents)

    def _heuristic_assessment(
        self,
        query: str,
        documents: list[Document],
    ) -> tuple[bool, str, list[str]]:
        """
        Rule-based assessment of evidence sufficiency.

        Returns:
            Tuple of (is_sufficient, reason, gap_queries)
        """
        # Extract query terms
        query_terms = set(re.findall(r"\b\w{3,}\b", query.lower()))

        if not query_terms:
            return True, "No specific terms to match", []

        # Check coverage
        matched_terms = set()
        for doc in documents:
            content_lower = (doc.content or "").lower()
            for term in query_terms:
                if term in content_lower:
                    matched_terms.add(term)

        coverage = len(matched_terms) / len(query_terms) if query_terms else 1.0

        # Consider average document score
        avg_score = sum(doc.score for doc in documents) / len(documents) if documents else 0.0

        # Combine signals
        is_sufficient = (
            coverage >= self.sufficiency_threshold
            and avg_score >= 0.3
            and len(documents) >= 3
        )

        if is_sufficient:
            return True, f"Coverage: {coverage:.0%}, Avg score: {avg_score:.2f}", []

        # Generate gap queries for missing terms
        missing_terms = query_terms - matched_terms
        gap_queries = []
        if missing_terms:
            # Focus follow-up queries on missing terms
            gap_queries.append(f"{query} {' '.join(list(missing_terms)[:3])}")

        return False, f"Coverage: {coverage:.0%}, missing: {missing_terms}", gap_queries

    def _build_evidence_summary(self, documents: list[Document], max_chars: int = 2000) -> str:
        """Build a summary of the evidence for LLM assessment."""
        summary_parts = []
        remaining = max_chars

        for i, doc in enumerate(documents[:10]):  # Max 10 docs
            title = (doc.metadata or {}).get("title", f"Document {i+1}")
            snippet = (doc.content or "")[:200]
            entry = f"[{i+1}] {title}: {snippet}..."

            if len(entry) > remaining:
                break

            summary_parts.append(entry)
            remaining -= len(entry)

        return "\n\n".join(summary_parts)

    async def _call_llm_for_assessment(self, query: str, evidence: str) -> str:
        """Call LLM to assess evidence sufficiency."""
        try:
            from .generation import AnswerGenerator

            runtime_kwargs = (
                {"credential_runtime": self.credential_runtime}
                if self.credential_runtime is not None
                else {}
            )
            generator = AnswerGenerator(
                provider=self.llm_provider,
                model=self.llm_model,
                **runtime_kwargs,
            )

            result = await generator.generate(
                query=query,
                context=evidence,
                prompt_template="evidence_gap_assessment",
                max_tokens=300,
            )

            if isinstance(result, dict):
                if result.get("provider") == "fallback":
                    raise ValueError("Provider returned a local fallback answer")
                return str(result.get("answer", ""))
            return str(result)

        except Exception:
            logger.warning("LLM assessment call failed")
            raise

    def _generate_variation(self, query: str, round_num: int) -> str:
        """Generate a query variation for additional retrieval."""
        variations = [
            f"{query} details",
            f"more about {query}",
            f"{query} examples",
            f"{query} explanation",
        ]
        idx = (round_num - 1) % len(variations)
        return variations[idx]

    def assess_evidence_gaps(
        self,
        query: str,
        evidence: list[Document],
    ) -> list[str]:
        """
        Synchronous method to identify gaps in evidence.

        Args:
            query: The original query
            evidence: Current evidence documents

        Returns:
            List of follow-up queries to fill gaps
        """
        _, _, gap_queries = self._heuristic_assessment(query, evidence)
        return gap_queries

    def merge_results(self, rounds: list[list[Document]]) -> list[Document]:
        """
        Merge and deduplicate results from multiple rounds.

        Args:
            rounds: List of document lists from each round

        Returns:
            Deduplicated list of documents, sorted by score
        """
        seen_hashes: set[str] = set()
        merged: list[Document] = []

        for round_docs in rounds:
            for doc in round_docs:
                doc_hash = _compute_document_hash(doc)
                if doc_hash not in seen_hashes:
                    seen_hashes.add(doc_hash)
                    merged.append(doc)

        # Sort by score descending
        merged.sort(key=lambda d: d.score, reverse=True)
        return merged


# Module-level convenience function
async def accumulate_evidence(
    query: str,
    initial_results: list[Document],
    retrieval_fn,
    max_rounds: int = 3,
    time_budget_sec: Optional[float] = None,
    credential_runtime: Any = None,
) -> AccumulationResult:
    """
    Convenience function for evidence accumulation.

    Args:
        query: The search query
        initial_results: Documents from initial retrieval
        retrieval_fn: Async function for additional retrieval
        max_rounds: Maximum number of rounds
        time_budget_sec: Optional time budget
        credential_runtime: Optional request-scoped provider credential runtime

    Returns:
        AccumulationResult with all evidence
    """
    accumulator = EvidenceAccumulator(
        max_rounds=max_rounds,
        credential_runtime=credential_runtime,
    )
    return await accumulator.accumulate(
        query=query,
        initial_results=initial_results,
        retrieval_fn=retrieval_fn,
        time_budget_sec=time_budget_sec,
    )
