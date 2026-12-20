"""Faithfulness evaluator for the RAG pipeline.

Provides LLM-based evaluation of faithfulness, measuring whether generated
answers are grounded in retrieved context using a claim-level approach:

1. Extract atomic factual claims from the LLM response
2. Verify each claim against the retrieved context
3. Score = supported_claims / total_claims

A valid empty claim list scores 1.0. A malformed extraction or verdict leaves
the score unset and reports invalid_model_output in the result metadata.

This complements the existing guardrails.py (which does hard-citation and
numeric fidelity checks) by providing a scored faithfulness metric with
per-claim breakdown, useful for debugging hallucinations.

Ported from RAGnarok-AI's faithfulness evaluator, adapted for tldw_server2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from loguru import logger

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls.structured_output import (
    StructuredOutputParseError,
    parse_first_json_container,
)

from .rag_protocols import LLMProtocol

# Re-export for backwards compatibility
LLMCallable = LLMProtocol


class _FaithfulnessLLM(Protocol):
    """The evaluator only sends a prompt to its LLM."""

    async def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class ClaimVerification:
    """Verification result for a single extracted claim.

    Attributes:
        claim: The extracted atomic claim from the response.
        supported: Whether the claim is supported by the provided context.
        reasoning: Explanation for the verification decision.
    """

    claim: str
    supported: bool
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "supported": self.supported,
            "reasoning": self.reasoning,
        }


@dataclass(frozen=True)
class FaithfulnessResult:
    """Detailed result of faithfulness evaluation.

    Attributes:
        score: Faithfulness score between 0.0 and 1.0, or None for an unavailable judgment.
        claims: List of extracted claims with verification results.
        reasoning: Overall reasoning for the score.
    """

    score: float | None
    claims: list[ClaimVerification]
    reasoning: str
    failure_code: str | None = None
    verification_available: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "faithfulness_score": self.score,
            "total_claims": len(self.claims),
            "supported_claims": sum(1 for c in self.claims if c.supported),
            "unsupported_claims": sum(1 for c in self.claims if not c.supported),
            "reasoning": self.reasoning,
            "claim_verifications": [c.to_dict() for c in self.claims],
        }
        if self.failure_code is not None:
            out.update(failure_code=self.failure_code, verification_available=self.verification_available)
        return out


def _unverified_by_policy() -> FaithfulnessResult:
    return FaithfulnessResult(
        score=None,
        claims=[],
        reasoning="Verification skipped: the request was refused.",
        failure_code="llm_policy_refused",
        verification_available=False,
    )


def _invalid_judgment() -> FaithfulnessResult:
    """An unusable extraction or verdict leaves the whole response unscored."""
    return FaithfulnessResult(
        score=None,
        claims=[],
        reasoning="The evaluator returned an invalid judgment.",
        failure_code="invalid_model_output",
        verification_available=False,
    )


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

CLAIM_EXTRACTION_PROMPT = """Extract all factual claims from the following response.
A claim is a single, atomic statement that can be verified as true or false.

Response: {response}

Return a JSON array of claims. Example format:
["Paris is the capital of France", "The Eiffel Tower is 330 meters tall"]

Only return the JSON array, nothing else."""

CLAIM_VERIFICATION_PROMPT = """Verify if the following claim is supported by the given context.

Claim: {claim}

Context: {context}

Answer with a JSON object containing:
- "supported": true if the claim is clearly supported by the context, false otherwise
- "reasoning": brief explanation for your decision

Only return the JSON object, nothing else."""


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class FaithfulnessEvaluator:
    """LLM-based faithfulness evaluator.

    Measures if generated answers are grounded in retrieved context
    using a claim extraction + verification approach.

    The evaluation process:
    1. Extract atomic claims from the generated response
    2. Verify each claim against the provided context
    3. Calculate score as: supported_claims / total_claims

    This is designed to complement (not replace) the existing guardrails
    in ``guardrails.py``.

    Args:
        llm: Any object implementing the ``LLMCallable`` protocol (async generate).
        max_claims: Maximum number of claims to extract and verify.
        propagate_errors: Re-raise provider failures for callers that need to
            distinguish unavailable verification from an unsupported claim.
    """

    def __init__(
        self,
        llm: _FaithfulnessLLM,
        max_claims: int = 25,
        propagate_errors: bool = False,
    ) -> None:
        self.llm = llm
        self.max_claims = max_claims
        self.propagate_errors = propagate_errors

    async def evaluate(
        self,
        response: str,
        context: str,
        query: str | None = None,
    ) -> float | None:
        """Evaluate faithfulness, returning a single score or None when the judgment is unavailable.

        Args:
            response: The generated response to evaluate.
            context: The retrieved context used for generation.
            query: Optional original query (unused, for protocol compat).

        Returns:
            Faithfulness score between 0.0 and 1.0, or None for an unavailable judgment.
        """
        result = await self.evaluate_detailed(response, context)
        return result.score

    async def evaluate_detailed(
        self,
        response: str,
        context: str,
    ) -> FaithfulnessResult:
        """Evaluate faithfulness with detailed claim-level results.

        Args:
            response: The generated response to evaluate.
            context: The retrieved context used for generation.

        Returns:
            FaithfulnessResult with score, claims, and reasoning.
        """
        # Handle empty response
        if not response.strip():
            return FaithfulnessResult(
                score=1.0,
                claims=[],
                reasoning="Empty response has no claims to verify.",
            )

        # Handle empty context
        if not context.strip():
            return FaithfulnessResult(
                score=0.0,
                claims=[],
                reasoning="No context provided to verify claims against.",
            )

        # Extract claims from response
        try:
            claims = await self._extract_claims(response)
        except LLMPolicyRefusal:
            return _unverified_by_policy()
        except Exception:
            if self.propagate_errors:
                raise
            logger.warning("Faithfulness: claim extraction failed")
            return FaithfulnessResult(
                score=0.0,
                claims=[],
                reasoning="Claim extraction failed.",
            )

        if claims is None:
            return _invalid_judgment()
        if not claims:
            return FaithfulnessResult(
                score=1.0,
                claims=[],
                reasoning="No verifiable claims found in the response.",
            )

        # Truncate to max_claims
        claims = claims[: self.max_claims]

        # Verify each claim against context
        verifications: list[ClaimVerification] = []
        for claim in claims:
            try:
                verification = await self._verify_claim(claim, context)
                if verification is None:
                    return _invalid_judgment()
                verifications.append(verification)
            except LLMPolicyRefusal:
                return _unverified_by_policy()  # one refused claim leaves the response unverified, not unsupported
            except Exception:
                if self.propagate_errors:
                    raise
                logger.warning(f"Faithfulness: claim verification failed for '{claim[:50]}...'")
                verifications.append(
                    ClaimVerification(
                        claim=claim,
                        supported=False,
                        reasoning="Verification failed.",
                    )
                )

        # Calculate score
        supported_count = sum(1 for v in verifications if v.supported)
        score = supported_count / len(verifications) if verifications else 1.0

        # Generate overall reasoning
        if score == 1.0:
            reasoning = "All claims in the response are supported by the context."
        elif score == 0.0:
            reasoning = "None of the claims in the response are supported by the context."
        else:
            reasoning = (
                f"{supported_count} out of {len(verifications)} claims "
                f"are supported by the context."
            )

        return FaithfulnessResult(
            score=score,
            claims=verifications,
            reasoning=reasoning,
        )

    async def _extract_claims(self, response: str) -> list[str] | None:
        """Extract factual claims from a response."""
        prompt = CLAIM_EXTRACTION_PROMPT.format(response=response)
        llm_response = await self.llm.generate(prompt)
        return _parse_json_array(llm_response)

    async def _verify_claim(self, claim: str, context: str) -> ClaimVerification | None:
        """Read a boolean verdict, accepting legacy true/false strings and integer 0/1."""
        prompt = CLAIM_VERIFICATION_PROMPT.format(claim=claim, context=context)
        llm_response = await self.llm.generate(prompt)
        result = _parse_json_object(llm_response)

        verdict = result.get("supported")
        if isinstance(verdict, bool):
            supported = verdict
        elif isinstance(verdict, int) and verdict in (0, 1):
            supported = bool(verdict)
        elif isinstance(verdict, str) and verdict.strip().lower() in {"true", "false"}:
            supported = verdict.strip().lower() == "true"
        else:
            return None
        reasoning = str(result.get("reasoning", "No reasoning provided."))

        return ClaimVerification(
            claim=claim,
            supported=supported,
            reasoning=reasoning,
        )


def _parse_json_array(text: str) -> list[str] | None:
    """Read claims from an array or legacy wrapper. Only an explicit empty array certifies no claims."""
    try:
        container = parse_first_json_container(text)
        payload = container.get("claims") if isinstance(container, dict) else container
        if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
            return None
        if payload:
            return [claim for claim in payload if claim.strip()] or None
        return []
    except StructuredOutputParseError:
        return None


def _parse_json_object(text: str) -> dict[str, object]:
    """Parse a JSON object from LLM response, with fallback extraction."""
    try:
        payload = parse_first_json_container(text)
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], dict):
            return payload[0]
    except StructuredOutputParseError:
        pass

    return {}
