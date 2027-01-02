"""Finalization must not depend on module globals after explicit Chroma shutdown."""

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma

pytestmark = pytest.mark.unit


def test_closed_manager_survives_module_teardown(tmp_path, monkeypatch):
    """CPython can clear module globals before releasing a retained manager."""
    client = Mock()
    with chroma.ChromaDBManager("43", {"USER_DB_BASE_DIR": str(tmp_path)}, client=client) as manager:
        assert manager.client is client
    with monkeypatch.context() as teardown:
        teardown.setattr(chroma, "contextlib", None)
        manager.__del__()
    client.close.assert_called_once_with()


def test_normal_finalization_releases_client_once(tmp_path):
    """The fallback remains useful when a caller forgets to close a live client."""
    client = Mock()
    manager = chroma.ChromaDBManager("43", {"USER_DB_BASE_DIR": str(tmp_path)}, client=client)
    manager.__del__()
    manager.close()
    client.close.assert_called_once_with()


def test_finalizing_runtime_does_not_enter_client_code(tmp_path, monkeypatch):
    """Late cleanup cannot safely call SDK code after the interpreter starts clearing modules."""
    client = Mock()
    with chroma.ChromaDBManager("43", {"USER_DB_BASE_DIR": str(tmp_path)}, client=client) as manager:
        with monkeypatch.context() as teardown:
            teardown.setattr(chroma, "sys", Mock(is_finalizing=lambda: True))
            teardown.setattr(chroma, "contextlib", None)
            manager.__del__()
        client.close.assert_not_called()
    client.close.assert_called_once_with()


def test_partial_initialization_survives_module_teardown(monkeypatch):
    """A rejected constructor can leave a manager without locks or a client."""
    manager = object.__new__(chroma.ChromaDBManager)
    with monkeypatch.context() as teardown:
        teardown.setattr(chroma, "contextlib", None)
        manager.__del__()
