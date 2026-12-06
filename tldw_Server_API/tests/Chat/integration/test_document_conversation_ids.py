"""Conversation identity at the document generation HTTP boundary."""

import json

import pytest

from tldw_Server_API.app.api.v1.API_Deps.chat_documents_deps import get_document_generator_service


@pytest.fixture
def recorded_jobs(authenticated_client, monkeypatch):
    """Record the first service access and every job admitted by the mounted routes."""
    events = []

    class RecordingService:
        def __init__(self, db):
            events.append("service")

        def create_generation_job(self, *, conversation_id, **kwargs):
            events.append(conversation_id)
            return "test-job"

    monkeypatch.setitem(
        authenticated_client.app.dependency_overrides,
        get_document_generator_service,
        lambda: RecordingService,
    )
    return events


def post_ids(client, route, raw_ids):
    """Send numeric tokens verbatim, including exponent overflow and parser extensions."""
    payload = {"provider": "ollama", "model": "example", "async_generation": True}
    if route == "generate":
        payload["document_type"] = "summary"
        field = "conversation_id"
    else:
        payload.update(document_types=["summary"], api_key="unused")
        field = "conversation_ids"
    content = json.dumps(payload)[:-1] + f', "{field}": {raw_ids}' + "}"
    return client.post(
        f"/api/v1/chat/documents/{route}",
        content=content,
        headers={"Content-Type": "application/json"},
    )


@pytest.mark.parametrize("route", ["generate", "bulk"])
@pytest.mark.parametrize("token", ["true", "1.9", "1.0", "9007199254740993.0", "1e400", "-1e400", "NaN"])
def test_invalid_conversation_id_is_rejected_before_service_work(authenticated_client, recorded_jobs, route, token):
    supplied = token if route == "generate" else f'[17, {token}]'
    response = post_ids(authenticated_client, route, supplied)
    assert response.status_code == 422, response.text
    expected_location = ["body", "conversation_id"] if route == "generate" else ["body", "conversation_ids", 1]
    assert response.json()["detail"][0]["loc"] == expected_location
    assert recorded_jobs == []


@pytest.mark.parametrize("route", ["generate", "bulk"])
def test_document_jobs_preserve_string_and_integer_ids(authenticated_client, recorded_jobs, route):
    uuid = "9eddbd8f-81e7-4bbe-ae1a-7bb371ac1ced"
    values = [17, 9007199254740993, "  " + uuid + "  ", "00017"]
    expected = ["17", "9007199254740993", uuid, "00017"]
    if route == "bulk":
        responses = [post_ids(authenticated_client, route, json.dumps(values))]
        events = ["service", *expected]
    else:
        responses = [post_ids(authenticated_client, route, json.dumps(value)) for value in values]
        events = [entry for value in expected for entry in ("service", value)]
    assert all(200 <= response.status_code < 300 for response in responses), [r.text for r in responses]
    assert recorded_jobs == events
