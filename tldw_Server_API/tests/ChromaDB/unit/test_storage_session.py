"""Regression coverage for Chroma's native lock across SDK shutdown."""

from pathlib import Path

import pytest

from tldw_Server_API.app.core.Embeddings.chroma_storage import (
    ChromaStorageError,
    StorageSession,
)


def test_shutdown_reentry_preserves_the_outer_lock(tmp_path: Path) -> None:
    """A cleanup callback cannot replace the lock or strand the next reader."""
    path = tmp_path / "owner" / "store"
    path.mkdir(parents=True)
    session = StorageSession(path, timeout=0.1)
    reader = StorageSession(path, timeout=0.1)
    calls = []

    def stop() -> None:
        """Simulate a manager finalizer entering the session while the SDK stops."""
        with pytest.raises(ChromaStorageError, match="vector_busy") as caught, session:
            pytest.fail("The shutting-down SDK must not be reused")
        assert caught.value.retryable
        with pytest.raises(ChromaStorageError, match="vector_busy"), reader:
            pytest.fail("The store must remain locked until shutdown finishes")
        calls.append("stopped")

    with session:
        session._stop = stop
        with session:
            assert session.epoch == 1
        assert not calls

    assert calls == ["stopped"]
    with reader:
        assert reader.epoch == 1
