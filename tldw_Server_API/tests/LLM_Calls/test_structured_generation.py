import pytest

from tldw_Server_API.app.core.LLM_Calls import capability_registry
from tldw_Server_API.app.core.LLM_Calls.structured_generation import (
    StructuredGenerationCapabilityError,
    StructuredGenerationParseError,
    StructuredGenerationSchemaError,
    negotiate_structured_response_mode,
    parse_and_validate_structured_output,
    resolve_structured_response_format,
    validate_structured_payload,
)


@pytest.mark.unit
def test_negotiates_json_schema_when_supported():
    decision = negotiate_structured_response_mode(
        provider="openai",
        requested={
            "type": "json_schema",
            "json_schema": {"name": "answer_schema", "schema": {"type": "object"}},
        },
        provider_capabilities={"response_format_types": ["json_object", "json_schema"]},
        allowed_fields={"response_format"},
    )

    assert decision.mode_used == "json_schema"
    assert decision.fallback_used is False
    assert decision.response_format.get("type") == "json_schema"


@pytest.mark.unit
def test_falls_back_to_json_object_when_json_schema_unsupported():
    decision = negotiate_structured_response_mode(
        provider="openai",
        requested={
            "type": "json_schema",
            "json_schema": {"name": "answer_schema", "schema": {"type": "object"}},
        },
        provider_capabilities={"response_format_types": ["json_object"]},
        allowed_fields={"response_format"},
    )

    assert decision.mode_used == "json_object"
    assert decision.fallback_used is True
    assert decision.response_format == {"type": "json_object"}


@pytest.mark.unit
def test_validate_structured_payload_raises_on_schema_mismatch():
    with pytest.raises(StructuredGenerationSchemaError):
        validate_structured_payload(
            payload={"answer": 123},
            schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        )


@pytest.mark.unit
def test_parse_and_validate_structured_output_accepts_valid_payload():
    payload = parse_and_validate_structured_output(
        raw_text='{"answer":"ok"}',
        schema={
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    )

    assert payload == {"answer": "ok"}


@pytest.mark.unit
def test_parse_and_validate_structured_output_raises_sanitized_parse_error():
    with pytest.raises(StructuredGenerationParseError) as exc_info:
        parse_and_validate_structured_output(
            raw_text="not json at all",
            schema={"type": "object"},
        )

    assert str(exc_info.value) == "Model output could not be parsed as JSON."


@pytest.mark.unit
def test_validate_structured_payload_raises_sanitized_schema_error():
    with pytest.raises(StructuredGenerationSchemaError) as exc_info:
        validate_structured_payload(
            payload={"answer": 123},
            schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        )

    assert str(exc_info.value) == "Model output did not match the requested JSON schema."


@pytest.mark.unit
def test_negotiation_propagates_unexpected_allowed_fields_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    def _boom(_provider: str) -> set[str]:
        raise RuntimeError("registry exploded")

    monkeypatch.setattr(capability_registry, "get_allowed_fields", _boom)

    with pytest.raises(RuntimeError, match="registry exploded"):
        negotiate_structured_response_mode(
            provider="openai",
            requested={
                "type": "json_schema",
                "json_schema": {
                    "name": "answer_schema",
                    "schema": {"type": "object"},
                },
            },
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "caps",
    [
        {"response_format_types": []},
        {"supports_json_object": False, "supports_json_schema": False},
    ],
)
def test_explicitly_disabled_formats_do_not_acquire_object_fallback(caps: dict) -> None:
    with pytest.raises(StructuredGenerationCapabilityError):
        negotiate_structured_response_mode(
            provider="openai",
            requested={
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "object"}},
            },
            provider_capabilities=caps,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        (" oai ", "gpt-4o-mini", "json_schema"),
        ("openai", "gpt-6-luna", "json_schema"),
        ("openai", "gpt-4o-2024-08-06", "json_schema"),
        ("openai", "gpt-4o-mini-2024-07-18", "json_schema"),
        ("openai", "gpt-4o-2024-05-13", "json_object"),
        ("openai", "gpt-3.5-turbo", "json_object"),
        ("openrouter", "gpt-4o-mini", "json_object"),
        ("openai", None, "json_object"),
    ],
)
def test_schema_support_belongs_to_the_exact_provider_model(provider: str, model: str | None, expected: str) -> None:
    result = resolve_structured_response_format(
        provider, model=model, schema_name="answer", json_schema={"type": "object"}
    )
    assert result is not None and result["type"] == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("caps", "expected"),
    [
        ({"supports_json_object": True}, "json_schema"),
        ({"supports_json_schema": False}, "json_object"),
        ({"response_format_types": ["json_object"]}, "json_object"),
    ],
)
def test_partial_adapter_flags_only_constrain_declared_modes(caps: dict[str, bool | list[str]], expected: str) -> None:
    result = resolve_structured_response_format(
        "openai",
        model="gpt-4o-mini",
        schema_name="answer",
        json_schema={"type": "object"},
        provider_capabilities=caps,
    )
    assert result is not None and result["type"] == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("google", "gemini-2.5-pro"),
        ("mistral", "mistral-large-latest"),
        ("groq", "llama-3.3-70b-versatile"),
        ("ollama", "llama3.2"),
    ],
)
def test_catalog_placeholder_json_mode_false_does_not_block_json_capable_providers(
    provider: str, model: str
) -> None:
    object_decision = negotiate_structured_response_mode(
        provider=provider,
        model=model,
        requested={"type": "json_object"},
        allowed_fields={"response_format"},
    )
    assert object_decision.mode_used == "json_object"
    assert object_decision.fallback_used is False

    schema_decision = negotiate_structured_response_mode(
        provider=provider,
        model=model,
        requested={"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}},
        allowed_fields={"response_format"},
    )
    assert schema_decision.mode_used == "json_object"
    assert schema_decision.fallback_used is True


@pytest.mark.unit
@pytest.mark.parametrize("model", ["claude-sonnet-4-5", "claude-sonnet-4-6", None])
@pytest.mark.parametrize(
    "requested",
    [
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}},
    ],
)
def test_anthropic_rejects_structured_modes_for_all_models(
    model: str | None, requested: dict
) -> None:
    with pytest.raises(StructuredGenerationCapabilityError):
        negotiate_structured_response_mode(
            provider="anthropic",
            model=model,
            requested=requested,
            allowed_fields={"response_format"},
        )
