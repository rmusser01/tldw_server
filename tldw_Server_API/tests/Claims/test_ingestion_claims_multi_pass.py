from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Claims_Extraction import ingestion_claims as ingestion
from tldw_Server_API.app.core.Claims_Extraction.ingestion_claims import extract_claims_for_chunks
from tldw_Server_API.app.core.config import settings


@pytest.mark.unit
def test_ingestion_multi_pass_dedupes_repeated_claims(monkeypatch):
    import tldw_Server_API.app.core.Claims_Extraction.ingestion_claims as ingestion_mod

    calls = {"count": 0}

    def _fake_chat_api_call(
        api_endpoint: str,
        messages_payload: list[dict[str, Any]],
        api_key: str | None = None,
        temp: float | None = None,
        system_message: str | None = None,
        *,
        streaming: bool = False,
        model: str | None = None,
        response_format: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Return a deterministic repeated-claim JSON payload for each call."""
        _ = (
            api_endpoint,
            messages_payload,
            api_key,
            temp,
            system_message,
            streaming,
            model,
            response_format,
            kwargs,
        )
        calls["count"] += 1
        return '{"claims": [{"text": "Repeated ingestion claim."}]}'

    monkeypatch.setitem(settings, "CLAIMS_EXTRACTION_PASSES", 3)
    monkeypatch.setitem(settings, "CLAIMS_CONTEXT_WINDOW_CHARS", 0)
    monkeypatch.setattr(ingestion_mod, "chat_api_call", _fake_chat_api_call, raising=False)

    claims = extract_claims_for_chunks(
        [{"text": "Repeated ingestion claim.", "metadata": {"chunk_index": 0}}],
        extractor_mode="openai",
        max_per_chunk=3,
    )

    assert calls["count"] == 3
    assert len(claims) == 1
    assert claims[0]["claim_text"] == "Repeated ingestion claim."


@pytest.mark.unit
def test_ingestion_context_window_includes_previous_chunk_tail(monkeypatch):
    import tldw_Server_API.app.core.Claims_Extraction.ingestion_claims as ingestion_mod

    observed_prompts: list[str] = []

    def _fake_chat_api_call(
        api_endpoint: str,
        messages_payload: list[dict[str, Any]],
        api_key: str | None = None,
        temp: float | None = None,
        system_message: str | None = None,
        *,
        streaming: bool = False,
        model: str | None = None,
        response_format: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Capture prompt text and return chunk-specific claims as JSON."""
        _ = (
            api_endpoint,
            api_key,
            temp,
            system_message,
            streaming,
            model,
            response_format,
            kwargs,
        )
        prompt = str(messages_payload[0].get("content") if messages_payload else "")
        observed_prompts.append(prompt)
        if "second chunk" in prompt:
            return '{"claims": [{"text": "She later confirms the result in the second chunk."}]}'
        return '{"claims": [{"text": "Chunk one introduces Alice and key details."}]}'

    def _fake_load_prompt(_module: str, key: str) -> str | None:
        """Return a context-aware test prompt template for claims extraction."""
        if key == "claims_extractor_prompt":
            return (
                "Extract up to {max_claims} claims.\\n"
                "CONTEXT (do not extract claims from this):\\n{context}\\n\\n"
                "CHUNK (extract claims only from this):\\n{chunk}"
            )
        return None

    monkeypatch.setitem(settings, "CLAIMS_EXTRACTION_PASSES", 1)
    monkeypatch.setitem(settings, "CLAIMS_CONTEXT_WINDOW_CHARS", 12)
    monkeypatch.setattr(ingestion_mod, "chat_api_call", _fake_chat_api_call, raising=False)
    monkeypatch.setattr(ingestion_mod, "load_prompt", _fake_load_prompt)

    chunks = [
        {"text": "Chunk one introduces Alice and key details.", "metadata": {"chunk_index": 0}},
        {"text": "She later confirms the result in the second chunk.", "metadata": {"chunk_index": 1}},
    ]

    claims = extract_claims_for_chunks(chunks, extractor_mode="openai", max_per_chunk=1)

    assert claims
    assert len(observed_prompts) == 2
    first_tail = chunks[0]["text"][-12:]
    assert "CONTEXT (do not extract claims from this):" in observed_prompts[1]
    assert "CHUNK (extract claims only from this):" in observed_prompts[1]
    assert first_tail in observed_prompts[1]
    assert chunks[1]["text"] in observed_prompts[1]
    assert "{context}" not in observed_prompts[1]
    assert "{chunk}" not in observed_prompts[1]


@pytest.mark.unit
def test_ingestion_context_window_skips_unaligned_claims_and_alignment_events(
    monkeypatch,
):
    import tldw_Server_API.app.core.Claims_Extraction.ingestion_claims as ingestion_mod

    alignment_events: list[dict[str, object]] = []

    def _fake_chat_api_call(
        api_endpoint: str,
        messages_payload: list[dict[str, Any]],
        api_key: str | None = None,
        temp: float | None = None,
        system_message: str | None = None,
        *,
        streaming: bool = False,
        model: str | None = None,
        response_format: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Return a non-aligning claim payload used to test skip behavior."""
        _ = (
            api_endpoint,
            messages_payload,
            api_key,
            temp,
            system_message,
            streaming,
            model,
            response_format,
            kwargs,
        )
        return '{"claims": [{"text": "Claim that does not exist in either chunk."}]}'

    def _record_alignment_event(**kwargs: object) -> None:
        """Collect alignment event payloads emitted during extraction."""
        alignment_events.append(kwargs)

    monkeypatch.setitem(settings, "CLAIMS_EXTRACTION_PASSES", 1)
    monkeypatch.setitem(settings, "CLAIMS_CONTEXT_WINDOW_CHARS", 16)
    monkeypatch.setattr(ingestion_mod, "chat_api_call", _fake_chat_api_call, raising=False)
    monkeypatch.setattr(
        ingestion_mod,
        "record_claims_alignment_event",
        _record_alignment_event,
    )

    chunks = [
        {"text": "Chunk one text only.", "metadata": {"chunk_index": 0}},
        {"text": "Chunk two text only.", "metadata": {"chunk_index": 1}},
    ]

    claims = extract_claims_for_chunks(chunks, extractor_mode="openai", max_per_chunk=1)

    assert claims == []
    assert alignment_events == []


@pytest.mark.unit
@given(
    candidates=st.lists(
        st.tuples(
            st.sampled_from([0, "0", 1, 2]),
            st.sampled_from(["A B", " a  b ", "b", None]),
            st.sampled_from([None, (0, 4), (1, 5), (4, 8), (9, 10), (-1, 5), ("2", "6")]),
        ),
        max_size=30,
    )
)
@example(
    candidates=[
        (0, "A B", (0, 4)),
        (0, " a  b ", (1, 5)),
        ("0", "A B", (4, 8)),
        (0, "A B", None),
        (0, "A B", (9, 10)),
        (1, "A B", None),
        (1, "A B", (0, 4)),
    ]
)
def test_dedupe_preserves_first_seen_order_and_span_semantics(candidates):
    """Only previously accepted spans can suppress a later pass."""
    rows = [
        {"chunk_index": chunk, "claim_text": text, "span": span, "pass": index}
        for index, (chunk, text, span) in enumerate(candidates)
    ]
    expected = []
    for row in rows:
        if not any(
            int(accepted["chunk_index"]) == int(row["chunk_index"])
            and ingestion._normalize_claim_text(accepted["claim_text"])
            == ingestion._normalize_claim_text(row["claim_text"])
            and ingestion._spans_overlap(ingestion._coerce_span(accepted["span"]), ingestion._coerce_span(row["span"]))
            for accepted in expected
        ):
            expected.append(row)
    assert ingestion._dedupe_claim_candidates(rows) == expected


@pytest.mark.unit
def test_distinct_keys_never_scan_prior_candidates(monkeypatch):
    from unittest.mock import Mock

    calls = 0

    class Candidate(dict):
        def get(self, key, default=None):
            nonlocal calls
            if key == "chunk_index":
                calls += 1
            return super().get(key, default)

    normalize = Mock(wraps=ingestion._normalize_claim_text)
    overlap = Mock(wraps=ingestion._spans_overlap)
    monkeypatch.setattr(ingestion, "_normalize_claim_text", normalize)
    monkeypatch.setattr(ingestion, "_spans_overlap", overlap)
    rows = [
        Candidate(chunk_index=chunk, claim_text=text, span=(0, 3))
        for chunk in range(1000)
        for text in ("alpha", "beta", "gamma")
    ]
    assert ingestion._dedupe_claim_candidates(rows) == rows
    assert normalize.call_count == len(rows)
    assert calls == len(rows)
    overlap.assert_not_called()
