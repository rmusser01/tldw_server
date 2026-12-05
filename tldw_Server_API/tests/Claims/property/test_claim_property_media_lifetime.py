"""Real minimal generated cases must retire only their owned Media resources."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory,
    is_factory_managed_backend,
)
from tldw_Server_API.tests.Claims.property import (
    test_claim_cluster_publication_order as publication,
)
from tldw_Server_API.tests.Claims.property import (
    test_claims_cluster_rebuild_recovery as recovery,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "module,name,inputs",
    [
        (
            publication,
            "test_arbitrary_publication_order_never_regresses_head_or_rewrites_replays",
            {"order": [1], "skips": set()},
        ),
        (
            recovery,
            "test_interleaved_generations_and_duplicate_replays_preserve_latest_output",
            {"order": [1, 2, 3, 4, 5], "skips": set(), "duplicates": []},
        ),
        (
            recovery,
            "test_failed_bounded_rebuild_leaves_prior_receipt_and_output_intact",
            {"text_size": 1, "excess": 1},
        ),
    ],
    ids=["publication", "interleaved", "bounded"],
)
def test_generated_media_handles_close_before_directory_removal(tmp_path, monkeypatch, module, name, inputs):
    """Run real minimal property bodies and inspect handles before actual removal."""
    foreign = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "foreign.db"))
    )
    foreign_pool = foreign.get_pool()
    foreign_handle = foreign_pool.get_connection()
    foreign_handle.execute("CREATE TABLE retained (value TEXT)")
    foreign_handle.execute("INSERT INTO retained VALUES ('foreign')")
    observed = []
    construct = module.MediaDatabase

    def record_database(*args, **kwargs):
        """Observe the real database and its actual SQLite handle, not a DB double."""
        db = construct(*args, **kwargs)
        pool = db.backend.get_pool()
        observed.append((db, pool, db.get_connection()))
        return db

    @contextmanager
    def checked_directory():
        """Make handle closure a precondition of the real TemporaryDirectory exit."""
        with TemporaryDirectory(dir=tmp_path) as directory:
            yield directory
            assert observed
            for db, pool, handle in observed:
                assert Path(db.db_path).parent == Path(directory)
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    handle.execute("SELECT 1")
                assert pool.get_stats()["closed"]
                assert not is_factory_managed_backend(db.backend)
            assert foreign_handle.execute("SELECT value FROM retained").fetchone()[0] == "foreign"
            assert not foreign_pool.get_stats()["closed"]

    monkeypatch.setattr(module, "MediaDatabase", record_database)
    monkeypatch.setattr(module, "TemporaryDirectory", checked_directory)
    try:
        getattr(module, name).hypothesis.inner_test(**inputs)
    finally:
        try:
            for db, pool, _handle in observed:
                try:
                    db.close_connection()
                finally:
                    pool.close_all()
            assert foreign_handle.execute("SELECT value FROM retained").fetchone()[0] == "foreign"
        finally:
            foreign_pool.close_all()
