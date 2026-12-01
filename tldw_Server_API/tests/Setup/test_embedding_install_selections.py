"""Check embedding selections at the shared schema and setup completion boundary."""
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import setup
from tldw_Server_API.app.api.v1.schemas.setup_schemas import SetupCompleteRequest
from tldw_Server_API.app.core.Setup.install_schema import EmbeddingsInstall


@pytest.fixture
def completion(monkeypatch):
    app = FastAPI()
    app.include_router(setup.router)
    app.dependency_overrides[setup._require_setup_write_access] = lambda: None
    complete = AsyncMock(return_value={
        "success": True,
        "message": "Plan accepted",
        "requires_restart": False,
        "install_plan_submitted": True,
    })
    monkeypatch.setattr(setup, "_complete_setup_flow", complete)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, complete


@pytest.mark.parametrize("field", ["huggingface", "custom", "onnx"])
@pytest.mark.parametrize("value", ["abc", 0, 12, False, {"model": "x"}, [17], ["valid", None]])
def test_malformed_embedding_selection_stops_before_installation(completion, field, value):
    client, complete = completion
    result = client.post("/setup/complete", json={"install_plan": {
        "embeddings": {field: value, "trusted_custom_model_acknowledged": True}
    }})
    assert result.status_code == 422
    assert result.json()["detail"][0]["loc"][:4] == ["body", "install_plan", "embeddings", field]
    complete.assert_not_awaited()


@pytest.mark.parametrize("field", ["huggingface", "custom", "onnx"])
def test_shared_request_preserves_order_after_normalization(field):
    selections = {field: [" Y ", "", " x ", " Y", "  "], "trusted_custom_model_acknowledged": True}
    validated = SetupCompleteRequest.model_validate({"install_plan": {"embeddings": selections}})
    assert getattr(validated.install_plan.embeddings, field) == ["Y", "x"]


def test_absent_empty_and_blank_only_selections_use_empty_defaults():
    assert EmbeddingsInstall(custom=["", " "], onnx=[]) == EmbeddingsInstall()


def test_completion_receives_normalized_model_ids(completion):
    client, complete = completion
    result = client.post("/setup/complete", json={"install_plan": {"embeddings": {
        "custom": [" m ", "m", "  ", "second"], "trusted_custom_model_acknowledged": True,
    }}})
    assert result.status_code == 200
    payload, _ = complete.await_args.args
    assert payload.install_plan.embeddings.custom == ["m", "second"]


def test_custom_install_requires_acknowledgement_before_completion(completion):
    client, complete = completion
    result = client.post("/setup/complete", json={"install_plan": {"embeddings": {
        "custom": [" custom/model "], "trusted_custom_model_acknowledged": False,
    }}})
    assert result.status_code == 422
    assert "acknowledgement" in result.json()["detail"][0]["msg"]
    complete.assert_not_awaited()
