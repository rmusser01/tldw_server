"""The chat path's prompt-size estimators agree (TASK-13843, review finding chat-7).

Rate limiting, the billing reservation, the usage-quota check, queue admission, the
prompt-cost guardrail, the post-call stream estimates and every recorded provider call's
estimate row (usage_accounting) size a prompt with one estimate:
``core.Utils.tokenizer.estimate_segment_tokens`` (data:image payloads redacted by one
pattern, four characters per token rounded up).
"""

import base64
import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.api.v1.schemas import chat_validators
from tldw_Server_API.app.core.Chat import (
    chat_service,
    completion_admission,
    completion_execution,
    completion_preparation,
)
from tldw_Server_API.app.core.Chat.prompt_cost_envelope import build_prompt_cost_envelope, estimate_segment_tokens
from tldw_Server_API.app.core.LLM_Calls import usage_accounting

_IMAGE = "data:image/png;base64," + "A" * 4000
_MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": _IMAGE}},
        ],
    },
]


@pytest.mark.unit
@pytest.mark.parametrize("extra", range(4), ids=lambda n: f"len_mod_4_plus_{n}")
def test_chat_prompt_estimators_agree_on_the_same_request(extra):
    messages = [*_MESSAGES, {"role": "user", "content": "x" * extra}]
    body = json.dumps(messages, default=str)
    expected = estimate_segment_tokens(body)

    assert chat_service.estimate_tokens_from_json(body) == expected
    assert chat_service._estimate_tokens_from_messages(messages) == expected
    assert usage_accounting._prompt_estimate({"messages": messages}) == expected


@pytest.mark.unit
def test_the_estimate_rounds_up():
    assert chat_service.estimate_tokens_from_json("abcde") == 2


@pytest.mark.unit
def test_an_empty_request_still_costs_one_token():
    assert chat_service.estimate_tokens_from_json("") == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "data:image," + "x" * 4000,
        "data:image/png," + "x" * 4000,
        "data:image/svg+xml," + "%3Csvg%3E" * 450,
        "data:image/png;base64," + "word\xa0" * 800,
        "data:image/png;base64," + "word-" * 800,
    ],
    ids=["no-media-type", "no-base64-marker", "url-encoded-svg", "nbsp-joined-words", "hyphen-joined-words"],
)
def test_data_image_text_without_a_real_image_is_counted(text):
    # AC4 decision (TASK-13843): only a real base64 image payload is left out of an estimate.
    body = json.dumps({"messages": [{"role": "user", "content": text}]})
    assert chat_service.estimate_tokens_from_json(body) >= 4000 // 4


@pytest.mark.unit
@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_a_wrapped_base64_image_is_still_left_out(line_break):
    wrapped = "data:image/png;base64," + ("A" * 76 + line_break) * 50
    body = json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": wrapped}}]}]})
    assert chat_service.estimate_tokens_from_json(body) < 100


@pytest.mark.unit
def test_a_wrapped_base64_image_is_left_out_of_the_guardrail_envelope():
    # An image-only message has no text part, so the envelope sizes its canonical JSON (review I1).
    url = "data:image/png;base64," + base64.encodebytes(b"\x89PNG" * 5000).decode()
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
    assert build_prompt_cost_envelope(messages).total_estimated_tokens < 100


@pytest.mark.unit
def test_the_size_check_counts_data_image_text_without_a_real_image(monkeypatch):
    monkeypatch.setenv("CHAT_REQUEST_MAX_SIZE", "1000")
    body = json.dumps({"messages": [{"role": "user", "content": "data:image," + "x" * 2000}]})
    with pytest.raises(ValueError, match="Request too large"):
        chat_validators.validate_request_size(body)


_ENDPOINT_REDACTORS = ("_sanitize_json_for_rate_limit", "_estimate_tokens_for_queue", "DATA_URI_REDACT_RE")
_SERVICE_REDACTORS = ("_sanitize_data_uris", "_sanitize_messages_for_token_estimate", "DATA_URI_REDACT_RE")
# chat.py and the completion modules moved out of it (TASK-13950.26) all size prompts; none may define its own estimator.
_COMPLETION_MODULES = (chat_endpoint, completion_admission, completion_preparation, completion_execution)


def own_redactors(module, names=_ENDPOINT_REDACTORS):
    """The estimator or redactor names ``module`` defines of its own."""
    return [name for name in names if hasattr(module, name)]


@pytest.mark.unit
@pytest.mark.parametrize("module", _COMPLETION_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_the_chat_handler_modules_have_no_redactor_or_estimator_of_their_own(module):
    assert own_redactors(module) == []
    if hasattr(module, "estimate_tokens_from_json"):
        assert module.estimate_tokens_from_json is chat_service.estimate_tokens_from_json


@pytest.mark.unit
def test_the_estimator_users_among_the_handler_modules_are_the_ones_checked():
    users = {m.__name__.rsplit(".", 1)[-1] for m in _COMPLETION_MODULES if hasattr(m, "estimate_tokens_from_json")}
    assert users >= {"chat", "completion_admission"}
    # Execution sizes queue admission with the estimate admission already made
    # for the request body, so it has no estimator of its own to check.
    assert "completion_execution" not in users


@pytest.mark.unit
def test_a_module_that_defines_an_estimator_of_its_own_is_reported():
    fake = SimpleNamespace(_estimate_tokens_for_queue=len, DATA_URI_REDACT_RE=None, other=1)
    assert own_redactors(fake) == ["_estimate_tokens_for_queue", "DATA_URI_REDACT_RE"]
    assert own_redactors(SimpleNamespace(other=1)) == []


@pytest.mark.unit
def test_chat_service_has_no_redactor_or_estimator_of_its_own():
    assert own_redactors(chat_service, _SERVICE_REDACTORS) == []
