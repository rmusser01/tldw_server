from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Embeddings import simplified_config
from tldw_Server_API.app.core.Embeddings.simplified_config import BatchingConfig, EmbeddingsConfig, load_config


@pytest.mark.unit
def test_embeddings_config_from_yaml_empty_file_uses_defaults():
    with tempfile.NamedTemporaryFile("w", delete=False) as handle:
        path = Path(handle.name)

    try:
        cfg = EmbeddingsConfig.from_yaml(str(path))
        assert isinstance(cfg, EmbeddingsConfig)
        assert cfg.default_provider == "openai"
        assert cfg.default_model == "text-embedding-3-small"
    finally:
        path.unlink(missing_ok=True)


@pytest.mark.unit
def test_embeddings_config_from_yaml_rejects_non_mapping_root():
    with tempfile.NamedTemporaryFile("w", delete=False) as handle:
        handle.write("- not\n- a\n- mapping\n")
        path = Path(handle.name)

    try:
        with pytest.raises(ValueError, match="must be a mapping"):
            EmbeddingsConfig.from_yaml(str(path))
    finally:
        path.unlink(missing_ok=True)


@pytest.mark.unit
def test_embeddings_config_from_dict_rejects_non_mapping():
    with pytest.raises(ValueError, match="must be a mapping"):
        EmbeddingsConfig.from_dict(["bad"])  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize("loader", [EmbeddingsConfig.from_yaml, load_config])
@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("max_batch_size", "0"),
        ("max_batch_size", "-1"),
        ("max_batch_size", "1.5"),
        ("max_batch_size", "true"),
        ("batch_timeout_ms", "-0.5"),
        ("batch_timeout_ms", ".nan"),
        ("batch_timeout_ms", ".inf"),
        ("batch_timeout_ms", "'10'"),
        ("batch_timeout_ms", "false"),
    ],
)
def test_invalid_batch_limits_in_yaml_fail_during_load(tmp_path, loader, setting, value):
    path = tmp_path / "embeddings.yaml"
    path.write_text(f"batching:\n  {setting}: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=setting):
        loader(str(path))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("setting", "value"),
    [("max_batch_size", 0), ("max_batch_size", -2), ("batch_timeout_ms", -1)],
)
def test_explicit_invalid_batch_limits_fail_at_construction(setting, value):
    with pytest.raises(ValueError, match=setting):
        BatchingConfig(**{setting: value})


@pytest.mark.unit
def test_invalid_batch_reload_keeps_last_valid_config(tmp_path, monkeypatch):
    monkeypatch.setattr(simplified_config, "_config", None)
    monkeypatch.setattr(simplified_config, "_config_sources", {})
    path = tmp_path / "embeddings.yaml"
    path.write_text("batching:\n  batch_timeout_ms: 0.5\n", encoding="utf-8")
    active = simplified_config.reload_config(str(path))
    assert active.batching.batch_timeout_ms == 0.5
    sources = simplified_config.get_config_sources()

    path.write_text("batching:\n  max_batch_size: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_batch_size"):
        simplified_config.reload_config(str(path))

    assert simplified_config.get_config() is active
    assert simplified_config.get_config_sources() == sources
