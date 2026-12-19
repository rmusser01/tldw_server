"""Keep bad typed settings from silently resetting unrelated configuration."""

from configparser import ConfigParser
from pathlib import Path

import pytest

from tldw_Server_API.app.core import config, config_llm_providers

pytestmark = pytest.mark.unit


@pytest.fixture
def source(tmp_path, monkeypatch):
    """Exercise the real loader with a non-default provider and bounded uploads."""
    path = tmp_path / "config.txt"
    parser = ConfigParser(interpolation=None)
    parser.read(Path(config.__file__).parents[2] / "Config_Files" / "config.txt")
    parser.set("API", "default_api", "cohere")
    parser.set("Redis", "redis_host", "redis.example.invalid")
    parser.set("Redis", "redis_port", "6388")
    parser.set("Media-Processing", "max_pdf_file_size_mb", "12")
    parser.set("Media-Processing", "max_archive_internal_files", "7")
    for name in ("REDIS_HOST", "REDIS_PORT", "REDIS_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "db"))
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(path))

    def write(section, key, value):
        if not parser.has_section(section):
            parser.add_section(section)
        parser.set(section, key, value)
        with path.open("w", encoding="utf-8") as stream:
            parser.write(stream)
        config.clear_config_cache()

    try:
        yield write
    finally:
        config.clear_config_cache()


@pytest.mark.parametrize("value", ["", "private-input", "private-input%"])
def test_bad_timeout_preserves_startup_request_and_explicit_environment(source, value):
    source("Media-Processing", "pdf_conversion_timeout_seconds", value)
    messages = []
    sink = config.logger.add(messages.append, level="WARNING", format="{message}")
    try:
        with config.config_without_storage_initialization():
            settings = config.load_settings()
        provider = config_llm_providers.get_default_provider()
        snapshot = config.load_and_log_configs(environment={})
    finally:
        config.logger.remove(sink)
    assert (settings["REDIS_HOST"], settings["REDIS_PORT"]) == ("redis.example.invalid", 6388)
    assert provider == "cohere"
    assert config_llm_providers.config_default_llm_provider(snapshot) == "cohere"
    media = snapshot["media_processing"]
    assert media["pdf_conversion_timeout_seconds"] == 300
    assert (media["max_pdf_file_size_mb"], media["max_archive_internal_files"]) == (12, 7)
    warnings = "".join(messages)
    assert "Media-Processing" in warnings and "pdf_conversion_timeout_seconds" in warnings
    assert "private-input" not in warnings


@pytest.mark.parametrize("raw, expected", [(" 42 ", 42), ("0", 0), ("1_000", 1000)])
def test_timeout_keeps_integer_coercion_and_refresh(source, raw, expected):
    source("Media-Processing", "pdf_conversion_timeout_seconds", "invalid")
    assert config.loaded_config_data["media_processing"]["pdf_conversion_timeout_seconds"] == 300
    source("Media-Processing", "pdf_conversion_timeout_seconds", raw)
    assert config.loaded_config_data["media_processing"]["pdf_conversion_timeout_seconds"] == expected


@pytest.mark.parametrize("key", ["max_archive_internal_files", "max_pdf_file_size_mb", "max_document_file_size_mb"])
def test_invalid_upload_limits_reject_startup_and_request_without_disclosing_values(source, key):
    source("Media-Processing", key, "private-input")
    for read in (config.load_settings, config.validate_config, config_llm_providers.get_default_provider):
        with pytest.raises(ValueError, match=f"Media-Processing.*{key}") as caught:
            read()
        assert "private-input" not in str(caught.value)
    source("Media-Processing", key, "9")
    assert config.loaded_config_data["media_processing"][key] == 9


def test_invalid_api_flag_does_not_reset_provider(source):
    source("API", "huggingface_use_router_url_format", "private-input")
    assert config_llm_providers.get_default_provider() == "cohere"


def test_invalid_optional_numbers_keep_sibling_settings(source):
    source("RAG", "pgvector_host", "vectors.example.invalid")
    source("RAG", "pgvector_pool_size", "invalid")
    source("OCR", "backend_priority", "local")
    source("OCR", "page_concurrency_default", "invalid")
    projected = config.load_and_log_configs()
    assert projected["RAG"]["pgvector"]["host"] == "vectors.example.invalid"
    assert projected["RAG"]["pgvector"]["pool_size"] == 5
    assert projected["OCR"] == {"backend_priority": "local"}


def test_unrecoverable_projection_never_publishes_empty_fallback_or_raw_value(source):
    source("API", "default_api", "private-input%")
    for read in (config.load_settings, config.validate_config, config_llm_providers.get_default_provider):
        with pytest.raises(ValueError, match="API.*default_api") as caught:
            read()
        assert "private-input" not in str(caught.value)
    source("API", "default_api", "cohere")
    assert config_llm_providers.get_default_provider() == "cohere"


@pytest.mark.parametrize("document, dependent", [(None, 50), ("11", 11), ("0", 0)])
def test_legacy_upload_inheritance_preserves_zero_and_missing_defaults(monkeypatch, document, dependent):
    parser = ConfigParser()
    parser.add_section("Media-Processing")
    if document is not None:
        parser.set("Media-Processing", "max_document_file_size_mb", document)
    parser.set("Media-Processing", "max_code_file_size_mb", "3")
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    media = config.load_and_log_configs(environment={})["media_processing"]
    assert media["max_document_file_size_mb"] == (1024 if document is None else dependent)
    assert media["max_email_file_size_mb"] == media["max_unknown_file_size_mb"] == dependent
    assert media["max_code_file_size_mb"] == 3


def test_unexpected_assembly_error_is_sanitized_and_retried(monkeypatch):
    fail = True

    def load():
        if fail:
            raise ValueError("private-input")
        return ConfigParser()

    monkeypatch.setattr(config, "load_comprehensive_config", load)
    with pytest.raises(ValueError, match="Configuration assembly failed") as caught:
        config.load_and_log_configs()
    assert "private-input" not in str(caught.value)
    fail = False
    assert config.load_and_log_configs()["default_api"] == "openai"
