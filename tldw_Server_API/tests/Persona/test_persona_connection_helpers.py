import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Persona import connections as persona_connections

pytestmark = pytest.mark.unit


def test_render_template_value_logs_warning_for_invalid_format(monkeypatch: pytest.MonkeyPatch):
    warnings: list[str] = []

    monkeypatch.setattr(
        persona_connections.logger,
        "warning",
        lambda message, *args: warnings.append(str(message).format(*args)),
    )

    rendered = persona_connections.render_template_value(
        "Bearer sk-live-literal {secret",
        {"secret": "token"},
    )

    assert rendered == "Bearer sk-live-literal {secret"
    assert warnings
    assert "failed to render persona connection template" in warnings[0].lower()
    assert "sk-live-literal" not in warnings[0]


@pytest.mark.parametrize("field", ["{query}", "{{query}}"])
@given(suffix=st.text(max_size=40))
def test_template_keeps_payload_braces_literal_in_either_key_order(field: str, suffix: str) -> None:
    """Neither a later field nor the single-brace formatter may read inserted text."""
    query = "{part}/{{part}}/" + suffix
    for context in ({"query": query, "part": "notes"}, {"part": "notes", "query": query}):
        rendered = persona_connections.render_template_value("/{{part}}/" + field + "/{part}", context)
        assert rendered == f"/notes/{query}/notes"  # nosec B101


def test_connection_headers_and_nested_templates_keep_values_literal() -> None:
    """Connection values and nested bodies support both spellings and preserve non-string data."""
    payload = {"term": "{connection_id}", "limit": 5}
    headers, _ = persona_connections.build_connection_headers(
        {"id": "lookup", "headers_template": {"X-Query": "{{term}}/{connection_id}"}},
        payload=payload,
        extra_headers={"X-Limit": "{limit}"},
    )
    assert headers == {"X-Query": "{connection_id}/lookup", "X-Limit": "5"}  # nosec B101
    context = persona_connections.safe_template_context(payload, {"connection_id": "lookup"})
    body = {"items": ["{{term}}", {"text": "{connection_id}: {term}"}, 5, False, None]}
    rendered = persona_connections.render_nested_templates(body, context)
    assert rendered == {"items": ["{connection_id}", {"text": "lookup: {connection_id}"}, 5, False, None]}  # nosec B101


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("{missing}/{{missing}}", "{missing}/{missing}"),
        ("{{a.b}}/{name:>3}", "literal/  A"),
        ("{{{name}}}", "{A}"),
        ("{{name}}/{name}/{broken", "A/{name}/{broken"),
    ],
)
def test_template_preserves_existing_field_and_fallback_behavior(template: str, expected: str) -> None:
    """Keep unknown fields, format specifications, literal keys and malformed-template fallback."""
    rendered = persona_connections.render_template_value(template, {"name": "A", "a.b": "literal"})
    assert rendered == expected  # nosec B101
