from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as EC
from tldw_Server_API.app.core.exceptions import InvalidStoragePathError


def test_model_storage_base_dir_requires_allowlist_root():
    allow_root = EC._EMBEDDINGS_STORAGE_ALLOWLIST_ROOT
    candidate = allow_root / "embedding_models_data"

    normalized = EC._normalize_model_storage_base_dir(str(candidate))
    assert normalized == str(Path(candidate).resolve(strict=False))

    invalid_abs = allow_root.parent / "outside_models"
    with pytest.raises(InvalidStoragePathError):
        EC._normalize_model_storage_base_dir(str(invalid_abs))

    with pytest.raises(InvalidStoragePathError):
        EC._normalize_model_storage_base_dir("../outside_models")


def test_model_storage_subdir_rejects_traversal():
    allow_root = EC._EMBEDDINGS_STORAGE_ALLOWLIST_ROOT
    base_dir = EC._normalize_model_storage_base_dir(str(allow_root / "embedding_models_data"))

    resolved = EC._safe_model_storage_subdir(base_dir, "hf_cache", "hf_cache_dir_subpath")
    assert Path(resolved).resolve(strict=False).is_relative_to(Path(base_dir).resolve(strict=False))

    with pytest.raises(InvalidStoragePathError):
        EC._safe_model_storage_subdir(base_dir, "../escape", "hf_cache_dir_subpath")

    with pytest.raises(InvalidStoragePathError):
        EC._safe_model_storage_subdir(base_dir, "/abs/escape", "hf_cache_dir_subpath")


def _provider_config(provider: str, path: Path | None) -> dict:
    """Build a config without touching model storage."""
    model_id = f"{provider}:storage-test"
    model = {"provider": provider, "model_name_or_path": "storage-test"}
    if provider == "local_api":
        model["api_url"] = "http://localhost:8080/embeddings"
    return {
        "embedding_config": {
            "default_model_id": model_id,
            "model_storage_base_dir": str(path) if path else None,
            "models": {model_id: model},
        }
    }


@pytest.mark.parametrize("provider", ["openai", "local_api"])
@pytest.mark.parametrize("storage", ["read_only", "unset"])
def test_http_providers_skip_model_storage(monkeypatch, tmp_path, provider, storage):
    monkeypatch.setattr(EC, "_EMBEDDINGS_STORAGE_ALLOWLIST_ROOT", tmp_path.resolve())
    path = tmp_path / "models" if storage == "read_only" else None
    config = _provider_config(provider, path)
    fetch = Mock()
    fetch.return_value.status_code = 200
    fetch.return_value.json.return_value = (
        {"data": [{"index": 0, "embedding": [0.1, 0.2]}]} if provider == "openai" else {"embeddings": [[0.1, 0.2]]}
    )
    monkeypatch.setattr("tldw_Server_API.app.core.http_client.fetch", fetch)
    filesystem = Mock(wraps=EC.os)
    filesystem.makedirs.side_effect = PermissionError("read-only model directory")
    monkeypatch.setattr(EC, "os", filesystem)

    result = EC.create_embeddings_batch(
        ["hello"],
        config,
        credentials_resolved=True,
        api_key_override="test-key",
        base_url_override="http://localhost:8080/embeddings" if provider == "local_api" else None,
    )

    assert result == [[0.1, 0.2]]
    fetch.assert_called_once()
    filesystem.makedirs.assert_not_called()


@pytest.mark.parametrize("provider", ["huggingface", "onnx"])
def test_local_providers_keep_model_storage_checks(monkeypatch, tmp_path, provider):
    monkeypatch.delenv("E2E_INPROCESS", raising=False)
    root = tmp_path / "allowed"
    monkeypatch.setattr(EC, "_EMBEDDINGS_STORAGE_ALLOWLIST_ROOT", root.resolve())
    for name in ("embedding_models", "model_last_used", "model_memory_usage", "model_in_use_counts"):
        monkeypatch.setattr(EC, name, {})
    loader = Mock()
    loader.return_value.create_embeddings.return_value = np.array([[0.3, 0.4]])
    monkeypatch.setattr(EC, "HuggingFaceEmbedder" if provider == "huggingface" else "ONNXEmbedder", loader)

    with pytest.raises(InvalidStoragePathError):
        EC.create_embeddings_batch(["hello"], _provider_config(provider, tmp_path / "outside"))

    root.mkdir()
    blocked = root / "blocked"
    blocked.touch()
    with pytest.raises(FileExistsError):
        EC.create_embeddings_batch(["hello"], _provider_config(provider, blocked))
    loader.assert_not_called()

    cache = root / "models"
    result = EC.create_embeddings_batch(["hello"], _provider_config(provider, cache))
    subdir = "huggingface_cache" if provider == "huggingface" else "onnx_models"
    assert (cache / subdir).is_dir()
    assert result == [[0.3, 0.4]]
