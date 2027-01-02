"""The retrieval store factory reads an operator's embedding width."""

import pytest

from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory import VectorStoreFactory

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("configured,expected", [
    ({}, 384), ({"embedding_dimension": 1024}, 1024),
    ({"embedding_dimension": "1024d"}, 384), ({"embedding_dimension": "-1"}, 384),
    ({"embedding_dimension": 0}, 384), ({"embedding_dimension": None}, 384), ({"embedding_dimension": True}, 384),
])
def test_only_a_positive_width_replaces_the_default(monkeypatch, configured, expected):
    """A mistyped width refuses workspace indexing. It must not break ordinary retrieval."""
    built: list[VectorStoreConfig] = []
    monkeypatch.setattr(
        VectorStoreFactory, "create_adapter", classmethod(lambda cls, config, initialize=False: built.append(config))
    )
    VectorStoreFactory.create_from_settings({"EMBEDDING_CONFIG": configured}, user_id="1")
    assert [config.embedding_dim for config in built] == [expected]
