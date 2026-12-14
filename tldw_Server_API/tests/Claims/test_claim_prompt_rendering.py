"""Capture the final prompts sent to both claim extraction provider boundaries."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Claims_Extraction import claims_engine, ingestion_claims
from tldw_Server_API.app.core.config import settings

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True], ids=["packaged", "env-file"])
async def test_extraction_prompts_keep_json_and_isolate_the_current_input(tmp_path, monkeypatch, override):
    config = Path(__file__).resolve().parents[2] / "Config_Files"
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(config))
    key = "TLDW_PROMPT_FILE_INGESTION__CLAIMS_EXTRACTOR_PROMPT"
    monkeypatch.delenv("TLDW_PROMPT_FILE_INGESTION__CLAIMS_EXTRACTOR_SYSTEM", raising=False)
    monkeypatch.delenv(key, raising=False)
    if override:
        path = tmp_path / "override.txt"
        path.write_text(
            'Count {max_claims} JSON {"ok":true} prior=[{context}] input=[{chunk}] source=[{answer}]', encoding="utf-8"
        )
        monkeypatch.setenv(key, str(path))
    monkeypatch.setitem(settings, "CLAIMS_CONTEXT_WINDOW_CHARS", 10)
    monkeypatch.setitem(settings, "CLAIMS_EXTRACTION_PASSES", 1)
    previous = "This previous chunk ends with a reference."
    source = "An example mentions {context} and literal braces."
    response = '{"claims":[{"text":"An example mentions literal braces."}]}'
    analyze = Mock(return_value=response)
    ingest = Mock(return_value=response)
    monkeypatch.setattr(ingestion_claims, "chat_api_call", ingest, raising=False)
    await claims_engine.LLMBasedClaimExtractor(analyze).extract(source, max_claims=3)
    ingestion_claims.extract_claims_for_chunks(
        [{"text": previous}, {"text": source}], extractor_mode="openai", max_per_chunk=3
    )
    assert ingest.call_count == 2
    answer_prompt = analyze.call_args.args[2]
    ingest_prompt = ingest.call_args.kwargs["messages_payload"][0]["content"]
    for prompt, context in ((answer_prompt, ""), (ingest_prompt, previous[-10:])):
        if override:
            assert prompt == f'Count 3 JSON {{"ok":true}} prior=[{context}] input=[{source}] source=[{source}]'
        else:
            assert "Extract up to 3 atomic" in prompt
            assert 'Return JSON: {"claims":[{"text":str}]}' in prompt
            assert prompt.endswith(
                f"CONTEXT (do not extract claims from this):\n{context}\n\nCHUNK (extract claims only from this):\n{source}"
            )


def test_renderer_preserves_python_formatting_and_embedded_fields():
    from tldw_Server_API.app.core.Claims_Extraction.prompt_validation import render_claims_prompt

    prompt = render_claims_prompt(
        'Example {{"count": {max_claims:02d}}} {context}: {chunk}',
        max_claims=4,
        answer="{answer}",
        context="{chunk}",
    )
    assert prompt == 'Example {"count": 04} {chunk}: {answer}'


def test_unsupported_attribute_stays_literal_in_answer_override():
    from tldw_Server_API.app.core.Claims_Extraction.prompt_validation import render_claims_prompt

    assert render_claims_prompt("{answer.note} {chunk}", answer="example", max_claims=1) == "{answer.note} example"
