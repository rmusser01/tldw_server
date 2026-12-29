"""Production YAML loading and safe failure behavior for explicit overrides."""

from pathlib import Path

import pytest

from tldw_Server_API.app.core.Embeddings import simplified_config

pytestmark = pytest.mark.unit


@pytest.fixture
def isolated_yaml(monkeypatch, tmp_path):
    """Keep unrelated environment and INI overrides out of preset checks."""
    monkeypatch.setattr(simplified_config, "get_config_section", lambda section: {})
    monkeypatch.setattr(simplified_config, "_config_sources", {})
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(tmp_path))
    for key in (
        "EMBEDDINGS_CONFIG_PATH",
        "EMBEDDINGS_DEFAULT_PROVIDER",
        "EMBEDDINGS_PROVIDER",
        "EMBEDDINGS_DEFAULT_MODEL",
        "EMBEDDINGS_MODEL",
        "EMBEDDINGS_API_URL",
        "EMBEDDINGS_LOCAL_API_URL",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.usefixtures("isolated_yaml")
@pytest.mark.parametrize("use_environment", [True, False])
def test_shipped_production_preset(monkeypatch, use_environment):
    preset = Path(__file__).resolve().parents[2] / "Config_Files/embeddings_production_config.yaml"
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    if use_environment:
        monkeypatch.setenv("EMBEDDINGS_CONFIG_PATH", str(preset))
    cfg = simplified_config.load_config(None if use_environment else str(preset))
    assert (cfg.default_provider, cfg.default_model) == ("openai", "text-embedding-3-small")
    assert [(p.name, p.enabled) for p in cfg.providers] == [
        ("openai", True),
        ("huggingface", True),
        ("cohere", False),
        ("local", False),
    ]
    assert cfg.providers[0].api_key == "fixture-only"
    assert cfg.default_model in cfg.providers[0].models
    assert cfg.resources.max_models_in_memory == 5
    assert cfg.resources.max_memory_gb == 2
    assert cfg.cache.max_size == 5000
    assert cfg.batching.enabled and cfg.batching.max_batch_size == 100
    assert cfg.security.max_input_length == 8192
    assert cfg.security.enable_rate_limiting and cfg.security.validate_embeddings


@pytest.mark.usefixtures("isolated_yaml")
@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "secret_marker: [",
        "- secret_marker",
        "cache: {secret_marker: 5}",
        "providers: {local: {name: ' '}}",
        "providers: [{name: ' '}]",
        "batching: {max_batch_size: 0}",
        "security: {max_input_length: -1}",
        "resources: {max_memory_gb: .nan}",
        "resources: {max_models_in_memory: 0}",
        "providers: [secret_marker]",
        "providers: {secret_marker: broken}",
        "security: {enable_rate_limiting: secret_marker}",
        "batching: {max_batch_size: secret_marker}",
    ],
)
def test_invalid_explicit_preset_fails_safely(content, tmp_path, monkeypatch):
    path = tmp_path / "preset.yml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setenv("EMBEDDINGS_CONFIG_PATH", str(path))
    with pytest.raises(ValueError, match="EMBEDDINGS_CONFIG_PATH") as failure:
        simplified_config.load_config()
    assert "secret_marker" not in str(failure.value)


@pytest.mark.usefixtures("isolated_yaml")
def test_optional_defaults_and_minimal_provider_mapping(tmp_path):
    assert simplified_config.load_config().default_provider == "openai"
    path = tmp_path / "minimal.yaml"
    path.write_text("providers: {local: {enabled: true}}\ndefault_provider: local\n", encoding="utf-8")
    cfg = simplified_config.load_config(str(path))
    assert cfg.default_provider == cfg.providers[0].name == "local"
