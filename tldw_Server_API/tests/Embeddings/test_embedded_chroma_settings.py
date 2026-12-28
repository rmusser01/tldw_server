"""Production local vector stores must never resolve to a network client."""

from pathlib import Path
from unittest.mock import Mock

import chromadb
import pytest

from tldw_Server_API.app.core.Embeddings.sharding import EmbeddingShardManager

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "implementation",
    ["chromadb.api.fastapi.FastAPI", "chromadb.api.async_fastapi.AsyncFastAPI", "unknown.Client"],
)
def test_shards_reject_nonlocal_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    implementation: str,
) -> None:
    """Stop before opening a client, including in a worker configured via the environment."""
    monkeypatch.setenv("CHROMA_API_IMPL", implementation)
    factory = Mock()
    monkeypatch.setattr(chromadb, "PersistentClient", factory)
    with pytest.raises(ValueError, match="embedded"):
        EmbeddingShardManager(base_path=str(tmp_path), num_shards=1)
    factory.assert_not_called()


@pytest.mark.parametrize("implementation", ["chromadb.api.rust.RustBindingsAPI", "chromadb.api.segment.SegmentAPI"])
def test_local_shards_preserve_backend_and_privacy_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    implementation: str,
) -> None:
    """Both supported local drivers retain the original per-shard directory and options."""
    monkeypatch.setenv("CHROMA_API_IMPL", implementation)
    factory = Mock()
    monkeypatch.setattr(chromadb, "PersistentClient", factory)
    EmbeddingShardManager(base_path=str(tmp_path), num_shards=1)
    settings = factory.call_args.kwargs["settings"]
    assert settings.chroma_api_impl == implementation
    assert settings.anonymized_telemetry is False
    assert factory.call_args.kwargs["path"] == str(tmp_path / "shard_0")


@pytest.mark.asyncio
async def test_managers_health_and_optimizers_refuse_http_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One environment override must never redirect per-owner operations or probes."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
    from tldw_Server_API.app.core.Embeddings.health_checks import HealthChecker, HealthStatus
    from tldw_Server_API.app.core.RAG.rag_service.chromadb_optimizer import (
        ChromaDBOptimizationConfig,
        ChromaDBOptimizer,
        OptimizedChromaStore,
    )

    monkeypatch.delenv("CHROMADB_FORCE_STUB", raising=False)
    monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.fastapi.FastAPI")
    factory = Mock()
    monkeypatch.setattr(chromadb, "PersistentClient", factory)
    with pytest.raises(ValueError, match="embedded"):
        ChromaDBManager("42", {"USER_DB_BASE_DIR": str(tmp_path)})
    with pytest.raises(ValueError, match="embedded"):
        OptimizedChromaStore(str(tmp_path), "owned")
    optimizer = ChromaDBOptimizer(ChromaDBOptimizationConfig())
    with pytest.raises(ValueError, match="embedded"):
        await optimizer.get_client(str(tmp_path))
    health = await HealthChecker.__new__(HealthChecker)._check_database_health()
    assert health.status == HealthStatus.UNHEALTHY
    factory.assert_not_called()


def test_new_shard_validates_configuration_again(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Splitting a shard must apply the same check as initial creation."""
    monkeypatch.delenv("CHROMA_API_IMPL", raising=False)
    factory = Mock()
    monkeypatch.setattr(chromadb, "PersistentClient", factory)
    manager = EmbeddingShardManager(base_path=str(tmp_path), num_shards=1)
    monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.async_fastapi.AsyncFastAPI")
    with pytest.raises(ValueError, match="embedded"):
        manager._split_shard(manager.get_shard_for_key("owned"))
    factory.assert_called_once()
