"""Exercise graph seed filtering with the PostgreSQL product schema."""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.Notes_Graph.filtered_seed_contract import assert_filtered_graph_seeds

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.mark.parametrize("filter_kind", ["tag", "source"])
def test_postgres_filtered_graph_seeds(
    pg_database_config: DatabaseConfig,
    monkeypatch: pytest.MonkeyPatch,
    filter_kind: str,
) -> None:
    """Check both filters against a real owner-scoped PostgreSQL database."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(db_path=":memory:", client_id="935804", backend=backend)
    try:
        assert_filtered_graph_seeds(db, monkeypatch, filter_kind)
    finally:
        db.close_all_connections()
