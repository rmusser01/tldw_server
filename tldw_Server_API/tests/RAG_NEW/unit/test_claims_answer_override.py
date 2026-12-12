"""Ensure Research Workspace verifies the selected answer against source evidence."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.RAG.rag_service.pipeline import claims
from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import VerificationOptions

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_answer_override_takes_precedence_over_stored_document_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A previous source extraction must never be reported as the user's answer."""
    answer = "Berlin is the capital of Germany."
    source_claim = "Paris is the capital of France."
    media = MagicMock()
    media.return_value.__enter__.return_value.execute_query.return_value.fetchall.return_value = [
        (source_claim,)
    ]
    monkeypatch.setattr(claims.up, "managed_media_database", media)
    engine = MagicMock()
    engine.run = AsyncMock(return_value={"claims": [{"text": answer}]})
    engine.verifier.verify = AsyncMock()
    monkeypatch.setattr(claims.up, "_resolve_claims_engine", lambda: lambda analyze: engine)
    config = SimpleNamespace(
        verification=VerificationOptions(
            answer_override=answer, enable_claims=True, doc_only_verification=True,
            numeric_precision_mode="academic",
        ),
        runtime=SimpleNamespace(credential_runtime=None),
        scope=SimpleNamespace(user_id=None),
        observability=SimpleNamespace(trace_id=None),
    )
    state = SimpleNamespace(
        result=SimpleNamespace(
            documents=[SimpleNamespace(metadata={"media_id": 42})],
            generated_answer=None, metadata={}, errors=[],
        ),
        skip_claims_due_to_groundedness=False, media_db_path="media.db", query="Capital?",
        nli_model=None,
    )

    await claims.run_claims(config, state)

    assert not state.result.errors
    engine.run.assert_awaited_once()
    assert engine.run.await_args.kwargs["answer"] == answer
    assert engine.run.await_args.kwargs["doc_only_mode"] is True
    assert engine.run.await_args.kwargs["numeric_precision_mode"] == "academic"
    assert state.result.metadata["claims"] == [{"text": answer}]
