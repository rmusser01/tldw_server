"""Regression coverage for Chroma's native lock across SDK shutdown."""

import os
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Embeddings import chroma_storage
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


@pytest.mark.parametrize("fails", [False, True])
def test_reopen_drops_only_the_sdk_and_keeps_the_store_locked(tmp_path: Path, monkeypatch, fails: bool) -> None:
    """A mid-session restart never unlocks the store or hands out a stopping SDK."""
    monkeypatch.setattr(chroma_storage, "_FAILED_SHUTDOWNS", {})
    path = tmp_path / "owner" / "store"
    path.mkdir(parents=True)
    session = StorageSession(path, timeout=0.1)
    reader = StorageSession(path, timeout=0.1)

    def stop() -> None:
        with pytest.raises(ChromaStorageError, match="vector_busy"), session:
            pytest.fail("The stopping SDK must not be reused")
        if fails:
            raise RuntimeError("stop failed")

    def restart() -> None:
        with session:
            session.sdk, session._stop = object(), stop
            with session:
                session.reopen()
                assert session.sdk is None
            assert session.epoch == 1
            with pytest.raises(ChromaStorageError, match="vector_busy"), reader:
                pytest.fail("The store must stay locked across the restart")

    if not fails:
        restart()
        with reader:
            assert reader.epoch == 1
        return
    with pytest.raises(ChromaStorageError, match="vector_shutdown"):
        restart()
    with pytest.raises(ChromaStorageError, match="vector_shutdown"), session:
        pytest.fail("A session with an unproven shutdown must stay closed")
    with pytest.raises(ChromaStorageError, match="vector_busy"), reader:
        pytest.fail("An unproven shutdown must keep the store locked")
    os.close(session._fd)
