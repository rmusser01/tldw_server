"""Request-level coverage for the add and ingestion job validation contract."""

import json

import pytest
from loguru import logger

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("route", ["/api/v1/media/add", "/api/v1/media/ingest/jobs"])
def test_validation_warning_omits_inputs_and_keeps_structured_feedback(test_client, auth_headers, route):
    marker = "synthetic-private-form-value"
    warnings = []
    sink = logger.add(warnings.append, level="WARNING", format="{message} {extra} {exception}")
    try:
        for repetitions in (1, 128):
            title = marker + "t" * (501 * repetitions)
            prompt = marker + "p" * (100_001 + repetitions)
            source = {"source": marker}
            response = test_client.post(
                route,
                headers=auth_headers,
                data={
                    "media_type": "document",
                    "transcription_model": "whisper-small",
                    "title": title,
                    "custom_prompt": prompt,
                    "urls": json.dumps([source] * repetitions),
                    "start_time": marker,
                },
            )
            assert response.status_code == 422
            errors = {tuple(error["loc"]): error for error in response.json()["detail"]}
            for field, value, limit in (("title", title, 500), ("custom_prompt", prompt, 100_000)):
                error = errors[(field,)]
                assert error["input"] == value
                assert error["type"] == "string_too_long"
                assert error["ctx"] == {"max_length": limit}
                assert error["msg"] and error["url"]
            assert errors[("urls", repetitions - 1)]["input"] == source
            assert errors[("start_time",)]["ctx"]["error"] == "Time format must be seconds or HH:MM:SS"
    finally:
        logger.remove(sink)

    assert all(marker not in warning for warning in warnings)
    validation_warnings = [str(warning) for warning in warnings if "custom_prompt" in warning]
    assert len(validation_warnings) == 2
    assert all("title" in warning and "string_too_long" in warning for warning in validation_warnings)
    assert all(len(warning) < 512 for warning in validation_warnings)
    assert all(
        "errors.pydantic.dev" not in warning and "Time format must" not in warning for warning in validation_warnings
    )
