"""Cold PostgreSQL opens must share one bounded installation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import monotonic

import pytest

from tldw_Server_API.app.core.DB_Management.chacha import postgres_schema
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.mark.parametrize("media_first", [False, True])
def test_cold_owners_share_bounded_sequence_maintenance(
    pg_restricted_backend,
    media_first: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise simultaneous owners before and after Media creates the shared log."""
    backend = pg_restricted_backend
    if media_first:
        from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

        media = MediaDatabase(":memory:", client_id="1", backend=backend)
        media.close_connection()
    sync = postgres_schema._sync_postgres_sequences
    durations = []
    ready = Barrier(2, timeout=10)

    def measure_sync(ctx, conn) -> None:
        """Record the total work while using real sequence maintenance."""
        start = monotonic()
        sync(ctx, conn)
        durations.append(monotonic() - start)

    def open_owner(client: str) -> float:
        """Verify that each returned handle sees a fully installed schema."""
        ready.wait()
        start = monotonic()
        db = CharactersRAGDB(":memory:", client_id=client, backend=backend)
        try:
            with backend.transaction() as conn:
                version = postgres_schema._get_schema_version_postgres(db.ctx, conn)
                assert version == db.ctx.postgres_schema_version  # nosec B101 - test the published version
                assert backend.execute(  # nosec B101 - test enforced row policies
                    "SELECT relrowsecurity AND relforcerowsecurity FROM pg_class WHERE oid='messages'::regclass",
                    connection=conn,
                ).scalar
                assert backend.execute(  # nosec B101 - test the search trigger
                    "SELECT EXISTS(SELECT 1 FROM pg_trigger WHERE tgrelid='flashcards'::regclass "
                    "AND tgname='flashcards_fts_tsv_update')",
                    connection=conn,
                ).scalar
        finally:
            db.close_connection()
        return monotonic() - start

    monkeypatch.setattr(postgres_schema, "_sync_postgres_sequences", measure_sync)
    with ThreadPoolExecutor(max_workers=2) as workers:
        cold = list(workers.map(open_owner, ("1", "2")))
        passes = len(durations)
        warm = list(workers.map(open_owner, ("1", "2")))
    print(f"cold={cold} warm={warm} passes={passes} repair_seconds={sum(durations):.3f}")
    assert len(durations) == passes  # nosec B101 - test warm reads
    assert 0 < passes <= 4  # nosec B101 - test installation work


def test_installation_batches_compiled_policies_and_script_statements() -> None:
    """Each fixed SQL block needs just one trip inside a fresh installation."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import build_chacha_rls_sql

    backend = Mock()
    ctx = SimpleNamespace(backend=backend, fresh_postgres_install=True, schema_name="test")
    conn = object()
    postgres_schema._ensure_chacha_rls_postgres(ctx, conn)
    backend.execute.assert_called_once_with("\n".join(build_chacha_rls_sql()), connection=conn)
    backend.reset_mock()
    postgres_schema._apply_postgres_migration_script(
        ctx,
        "CREATE TABLE a (n TEXT);\nCREATE TABLE b (n TEXT);",
        conn,
        expected_version=7,
    )
    assert backend.execute.call_count == 2  # nosec B101 - test script and version marker
    script = backend.execute.call_args_list[0].args[0]
    assert "CREATE TABLE a" in script and "CREATE TABLE b" in script  # nosec B101 - test batch completeness
