from types import SimpleNamespace

import pytest


class _FakeMetadataDB:
    def __init__(
        self,
        index_error=None,
        *,
        probe_result=None,
        probe_error=None,
        savepoint_errors=None,
    ):
        from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

        self.backend_type = BackendType.SQLITE
        self.client_id = "writer"
        self.events = []
        self.index_error = index_error
        self.probe_result = probe_result
        self.probe_error = probe_error
        self.savepoint_errors = dict(savepoint_errors or {})
        self.queries = []

    def execute_query(self, query, params=(), connection=None):
        self.queries.append((query, params, connection))
        for prefix, error in self.savepoint_errors.items():
            if query.startswith(prefix):
                raise error
        if "to_regclass(" in query:
            if self.probe_error is not None:
                raise self.probe_error
            return SimpleNamespace(fetchone=lambda: self.probe_result)
        if "DocumentVersionIdentifiers" in query and self.index_error is not None:
            raise self.index_error
        return SimpleNamespace(rowcount=1, fetchone=lambda: {"uuid": "uuid", "version": 2})

    def _log_sync_event(self, *args, **kwargs):
        self.events.append((args, kwargs))


def test_normalize_safe_metadata_doi_valid():


    from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

    sm = normalize_safe_metadata({"DOI": "10.1000/xyz.ABC-123"})
    assert sm.get("doi") == "10.1000/xyz.ABC-123"


def test_normalize_safe_metadata_doi_invalid_raises():


    from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

    with pytest.raises(ValueError):
        normalize_safe_metadata({"doi": "not-a-doi"})


def test_normalize_safe_metadata_pmcid_normalizes():


    from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

    sm = normalize_safe_metadata({"PMCID": "PMC123456"})
    assert sm.get("pmcid") == "123456"


def test_normalize_safe_metadata_pmid_digits():


    from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

    sm = normalize_safe_metadata({"pmid": "PMID 987654"})
    assert sm.get("pmid") == "987654"


def test_normalize_safe_metadata_arxiv_pass_through():


    from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

    sm = normalize_safe_metadata({"arXiv": "1706.03762v2"})
    assert sm.get("arxiv_id") == "1706.03762v2"


def test_update_version_safe_metadata_propagates_unexpected_identifier_index_failure():
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        update_version_safe_metadata_in_transaction,
    )

    db = _FakeMetadataDB(index_error=DatabaseError("constraint failed"))

    with pytest.raises(DatabaseError, match="constraint failed"):
        update_version_safe_metadata_in_transaction(
            db=db,
            dv_id=12,
            safe_metadata_json='{"doi":"10.1000/example"}',
            merged_metadata={"doi": "10.1000/example"},
            connection=object(),
        )


def test_update_version_safe_metadata_propagates_unrelated_unsupported_identifier_failure():
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        update_version_safe_metadata_in_transaction,
    )

    db = _FakeMetadataDB(index_error=DatabaseError("unsupported column type"))

    with pytest.raises(DatabaseError, match="unsupported column type"):
        update_version_safe_metadata_in_transaction(
            db=db,
            dv_id=12,
            safe_metadata_json='{"doi":"10.1000/example"}',
            merged_metadata={"doi": "10.1000/example"},
            connection=object(),
        )


def test_update_version_safe_metadata_skips_missing_identifier_table_for_legacy_schema():
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        update_version_safe_metadata_in_transaction,
    )

    db = _FakeMetadataDB(index_error=sqlite3.OperationalError("no such table: DocumentVersionIdentifiers"))

    update_version_safe_metadata_in_transaction(
        db=db,
        dv_id=12,
        safe_metadata_json='{"doi":"10.1000/example"}',
        merged_metadata={"doi": "10.1000/example"},
        connection=object(),
    )

    assert sum("DocumentVersion" in query for query, _, _ in db.queries) == 2  # nosec B101


def test_update_version_safe_metadata_uses_on_conflict_upsert_and_savepoint_on_postgres():
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        update_version_safe_metadata_in_transaction,
    )

    db = _FakeMetadataDB()
    db.backend_type = BackendType.POSTGRESQL
    update_version_safe_metadata_in_transaction(
        db=db,
        dv_id=7,
        safe_metadata_json="{}",
        merged_metadata={"doi": "10.1000/x"},
        connection=object(),
    )

    queries = [query for query, _params, _conn in db.queries]
    assert "SAVEPOINT document_version_identifiers" in queries
    assert "RELEASE SAVEPOINT document_version_identifiers" in queries
    ident_sql = next(query for query in queries if "DocumentVersionIdentifiers" in query)
    assert "ON CONFLICT (dv_id) DO UPDATE" in ident_sql


def test_version_write_savepoint_releases_only_on_success_and_preserves_primary_error():
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        version_write_savepoint,
    )

    ok_db = _FakeMetadataDB()
    with version_write_savepoint(ok_db, object()):
        pass
    assert [q for q, _, _ in ok_db.queries] == [
        "SAVEPOINT document_version_write",
        "RELEASE SAVEPOINT document_version_write",
    ]

    failing_cleanup_db = _FakeMetadataDB(
        savepoint_errors={"RELEASE SAVEPOINT": DatabaseError("cleanup boom")}
    )
    with pytest.raises(RuntimeError, match="primary failure"):
        with version_write_savepoint(failing_cleanup_db, object()):
            raise RuntimeError("primary failure")
    assert [q for q, _, _ in failing_cleanup_db.queries] == [
        "SAVEPOINT document_version_write",
        "ROLLBACK TO SAVEPOINT document_version_write",
        "RELEASE SAVEPOINT document_version_write",
    ]


@pytest.mark.parametrize(
    "cause_name",
    ["ConstraintViolationError", "AuthorizationDeniedError", "TransientContentionError"],
)
def test_write_version_identifiers_postgres_skips_regclass_probe_for_known_non_missing_causes(
    cause_name,
):
    from tldw_Server_API.app.core.DB_Management.backends import base as backend_base
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        write_version_identifiers,
    )

    cause_cls = getattr(backend_base, cause_name)
    wrapped = DatabaseError("Backend query execution failed")
    wrapped.__cause__ = cause_cls("redacted backend error")
    db = _FakeMetadataDB(index_error=wrapped)
    db.backend_type = BackendType.POSTGRESQL

    with pytest.raises(DatabaseError, match="Backend query execution failed"):
        write_version_identifiers(db, 11, {"doi": "10.1000/x"}, object())

    queries = [q for q, _, _ in db.queries]
    assert not any("to_regclass" in q for q in queries)
    assert "ROLLBACK TO SAVEPOINT document_version_identifiers" in queries
    assert "RELEASE SAVEPOINT document_version_identifiers" in queries


def test_write_version_identifiers_postgres_probe_failure_does_not_mask_original_error():
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        write_version_identifiers,
    )

    db = _FakeMetadataDB(
        index_error=DatabaseError("original backend write error"),
        probe_error=DatabaseError("probe failed"),
    )
    db.backend_type = BackendType.POSTGRESQL

    with pytest.raises(DatabaseError, match="original backend write error"):
        write_version_identifiers(db, 11, {"doi": "10.1000/x"}, object())

    assert any("to_regclass" in q for q, _, _ in db.queries)


def test_write_version_identifiers_postgres_tolerates_absent_legacy_table():
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
        write_version_identifiers,
    )

    db = _FakeMetadataDB(
        index_error=DatabaseError("redacted undefined table"),
        probe_result={"absent": True},
    )
    db.backend_type = BackendType.POSTGRESQL

    write_version_identifiers(db, 11, {"doi": "10.1000/x"}, object())

    queries = [q for q, _, _ in db.queries]
    assert "SAVEPOINT document_version_identifiers" in queries
    assert "ROLLBACK TO SAVEPOINT document_version_identifiers" in queries
    assert "RELEASE SAVEPOINT document_version_identifiers" in queries
    assert any("to_regclass" in q for q in queries)
