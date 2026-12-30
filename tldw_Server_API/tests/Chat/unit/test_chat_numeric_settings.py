"""Exercise chat registration with isolated settings and endpoint modules."""

import importlib
import sys
from configparser import ConfigParser

import pytest
from fastapi import FastAPI
from loguru import logger
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Chat import completion_settings
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

pytestmark = pytest.mark.unit

TTL_DEFAULT = "KNOWLEDGE_QA_SHARE_LINK_DEFAULT_TTL_SECONDS"
TTL_MAX = "KNOWLEDGE_QA_SHARE_LINK_MAX_TTL_SECONDS"
DEFAULTS = {
    "max_text_length_per_message": 400000,
    "max_messages_per_request": 1000,
    "max_images_per_request": 10,
    "analytics_max_range_days": 180,
    "tree_message_cap_default": 200,
    "tree_message_cap_max": 500,
    TTL_DEFAULT: 604800,
    TTL_MAX: 2592000,
}


def _load_chat(monkeypatch, options, env):
    """Reimport both modules without mutating cached module objects in other tests."""
    parser = ConfigParser()
    parser.read_string("[Chat-Module]\n" + "\n".join(f"{k}={v}" for k, v in options.items()))
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    for key in (TTL_DEFAULT, TTL_MAX, "CHAT_SAVE_DEFAULT", "DEFAULT_CHAT_SAVE"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    for module in (completion_settings, chat):
        package, _, name = module.__name__.rpartition(".")
        monkeypatch.delattr(sys.modules[package], name)
        monkeypatch.delitem(sys.modules, module.__name__)

    warnings = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        settings = importlib.import_module(completion_settings.__name__)
        endpoint = importlib.import_module(chat.__name__)
    finally:
        logger.remove(sink)
    values = {
        "max_text_length_per_message": settings.MAX_TEXT_LENGTH,
        "max_messages_per_request": settings.MAX_MESSAGES_PER_REQUEST,
        "max_images_per_request": settings.MAX_IMAGES_PER_REQUEST,
        "analytics_max_range_days": endpoint.ANALYTICS_MAX_RANGE_DAYS,
        "tree_message_cap_default": endpoint.TREE_MESSAGE_CAP_DEFAULT,
        "tree_message_cap_max": endpoint.TREE_MESSAGE_CAP_MAX,
        TTL_DEFAULT: endpoint._KNOWLEDGE_QA_SHARE_DEFAULT_TTL_SECONDS,
        TTL_MAX: endpoint._KNOWLEDGE_QA_SHARE_MAX_TTL_SECONDS,
    }
    return endpoint, values, "".join(warnings)


@pytest.mark.parametrize("key", DEFAULTS)
def test_bad_integer_does_not_block_router_registration(monkeypatch, key):
    bad = "invalid-private-setting"
    options, env = ({}, {key: bad}) if key in (TTL_DEFAULT, TTL_MAX) else ({key: bad}, {})
    endpoint, values, warnings = _load_chat(monkeypatch, options, env)
    app = FastAPI()
    app.include_router(endpoint.router, prefix="/api/v1/chat")
    app.include_router(endpoint.conversations_alias_router, prefix="/api/v1/chats")
    paths = {route.path for route in iter_served_routes(app.routes)}
    assert {
        "/api/v1/chat/completions",
        "/api/v1/chat/dictionaries",
        "/api/v1/chat/grammars",
        "/api/v1/chats/conversations",
    } <= paths
    assert values == DEFAULTS
    assert key in warnings and bad not in warnings


def test_chat_limits_keep_valid_configuration_and_environment_precedence(monkeypatch):
    options = {
        "max_text_length_per_message": " 1234 ",
        "max_messages_per_request": "15",
        "max_images_per_request": "0",
        "analytics_max_range_days": "10",
        "tree_message_cap_default": "33",
        "tree_message_cap_max": "44",
        "chat_save_default": "false",
    }
    env = {TTL_DEFAULT: "900", TTL_MAX: "1200", "CHAT_SAVE_DEFAULT": "1", "DEFAULT_CHAT_SAVE": "0"}
    endpoint, values, warnings = _load_chat(monkeypatch, options, env)
    assert values == {key: int((options | env)[key]) for key in DEFAULTS}
    assert endpoint.DEFAULT_SAVE_TO_DB is True
    assert not any(key in warnings for key in DEFAULTS)


def test_negative_chat_limits_and_inverted_defaults_respect_bounds(monkeypatch):
    options = {
        "max_text_length_per_message": "-55",
        "max_messages_per_request": "0",
        "max_images_per_request": "-77",
        "analytics_max_range_days": "0",
        "tree_message_cap_default": "50",
        "tree_message_cap_max": "-2",
    }
    endpoint, values, warnings = _load_chat(monkeypatch, options, {TTL_DEFAULT: "900", TTL_MAX: "100"})
    assert values == {
        "max_text_length_per_message": 1,
        "max_messages_per_request": 1,
        "max_images_per_request": 0,
        "analytics_max_range_days": 1,
        "tree_message_cap_default": 1,
        "tree_message_cap_max": 1,
        TTL_DEFAULT: 300,
        TTL_MAX: 300,
    }
    assert all(key in warnings for key in DEFAULTS)
    assert "-55" not in warnings and "-77" not in warnings
    request = endpoint.ConversationShareLinkCreateRequest
    assert request(ttl_seconds=300).ttl_seconds == 300
    for invalid in (299, 301):
        with pytest.raises(ValidationError):
            request(ttl_seconds=invalid)


def test_configured_caps_bound_missing_defaults(monkeypatch):
    _, values, warnings = _load_chat(monkeypatch, {"tree_message_cap_max": "5"}, {TTL_MAX: "3600"})
    assert values["tree_message_cap_default"] == values["tree_message_cap_max"] == 5
    assert values[TTL_DEFAULT] == values[TTL_MAX] == 3600
    assert "tree_message_cap_default" in warnings and TTL_DEFAULT in warnings


def test_invalid_interpolation_keeps_other_chat_options(monkeypatch):
    options = {"max_messages_per_request": "private%bad", "max_images_per_request": "2"}
    _, values, warnings = _load_chat(monkeypatch, options, {})
    assert values == {**DEFAULTS, "max_images_per_request": 2}
    assert "max_messages_per_request" in warnings and "private" not in warnings


def test_absent_chat_limits_use_defaults_without_diagnostics(monkeypatch):
    _, values, warnings = _load_chat(monkeypatch, {}, {})
    assert values == DEFAULTS
    assert not any(key in warnings for key in DEFAULTS)


def test_invalid_defaults_stay_within_valid_configured_caps(monkeypatch):
    options = {"tree_message_cap_default": "301", "tree_message_cap_max": "200"}
    _, values, warnings = _load_chat(monkeypatch, options, {TTL_DEFAULT: " ", TTL_MAX: "400"})
    assert values["tree_message_cap_default"] == values["tree_message_cap_max"] == 200
    assert values[TTL_DEFAULT] == values[TTL_MAX] == 400
    assert "tree_message_cap_default" in warnings and TTL_DEFAULT in warnings
