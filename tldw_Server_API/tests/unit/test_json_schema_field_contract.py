"""Compatibility checks for public JSON Schema fields shared by chat and workflow clients."""

import json
import runpy
from types import ModuleType

import pytest
from pydantic import BaseModel, ValidationError

from tldw_Server_API.app.core.Chat import chat_request_schemas as chat
from tldw_Server_API.app.core.Workflows.adapters.text import _config as text

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("module", [chat, text])
@pytest.mark.filterwarnings('error:Field name "schema".*shadows an attribute:UserWarning')
def test_schema_fields_are_declared_without_shadow_warnings(module: ModuleType) -> None:
    """Exercise class creation even if another test has already imported this module."""
    assert module.__file__
    runpy.run_path(module.__file__)


@pytest.fixture(params=[chat.ResponseFormatJsonSchemaSpec, text.JSONValidateConfig])
def model(request: pytest.FixtureRequest) -> type[BaseModel]:
    """Run the same serialization and update contract against both models."""
    return request.param


@pytest.fixture
def payload(model: type[BaseModel]) -> dict:
    """Include workflow defaults and a caller-provided extension in their original order."""
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    if model is chat.ResponseFormatJsonSchemaSpec:
        return {"name": "answer", "schema": schema, "strict": None}
    return {
        "timeout_seconds": None,
        "save_artifact": False,
        "data": {"answer": "yes"},
        "schema": schema,
        "strict": False,
        "extension": "retained",
    }


@pytest.mark.parametrize("by_alias", [False, True])
def test_schema_serialization(model: type[BaseModel], payload: dict, by_alias: bool) -> None:
    """An alias alone would leak the internal spelling through several of these APIs."""
    value = model.model_validate(payload)
    assert list(dict(value).items()) == list(payload.items())
    assert value.model_dump(by_alias=by_alias) == payload
    assert json.loads(value.model_dump_json(by_alias=by_alias)) == payload
    assert value.model_dump(include={"schema"}) == {"schema": payload["schema"]}
    assert "schema" not in value.model_dump(exclude={"schema"})
    for mode in ("validation", "serialization"):
        spec = model.model_json_schema(mode=mode, by_alias=by_alias)
        assert "schema" in spec["required"]
        assert spec["properties"]["schema"]["type"] == "object"


def test_schema_updates_use_public_key(model: type[BaseModel], payload: dict) -> None:
    """Copy updates, assignment and unset filtering use the same public key."""
    original = model.model_validate(payload)
    replacement = {"type": "integer"}
    updated = original.model_copy(update={"schema": replacement})
    assert updated.schema == replacement
    assert updated.model_dump(exclude_unset=True) == {**payload, "schema": replacement}
    updated.schema = {"type": "null"}
    assert dict(updated)["schema"] == {"type": "null"}
    assert original.schema == payload["schema"]


def test_schema_is_required(model: type[BaseModel], payload: dict) -> None:
    """The inherited class method must never become the field's default."""
    del payload["schema"]
    with pytest.raises(ValidationError) as error:
        model.model_validate(payload)
    assert [(issue["loc"], issue["type"]) for issue in error.value.errors()] == [(("schema",), "missing")]


def test_chat_request_round_trips_nested_schema() -> None:
    """The OpenAI-compatible envelope preserves its nested JSON Schema."""
    response_format = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}}
    request = chat.ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "Answer"}],
        response_format=response_format,
    )
    assert request.model_dump(exclude_unset=True)["response_format"] == response_format
    assert json.loads(request.model_dump_json(by_alias=False, exclude_none=True))["response_format"] == response_format
