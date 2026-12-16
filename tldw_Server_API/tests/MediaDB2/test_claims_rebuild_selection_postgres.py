"""Keyset selection keeps the Claims rebuild policy in restricted Postgres."""

import pytest

from tldw_Server_API.app.core.Claims_Extraction.claims_service import list_claims_rebuild_media_ids
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management.test_claim_cluster_rebuild_snapshot import seed
from tldw_Server_API.tests.MediaDB2.test_claim_cluster_rebuild_snapshot_postgres import pg_source_db as pg_source_db

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def test_claims_rebuild_selection_uses_postgres_age_and_visibility(pg_source_db):
    db = pg_source_db
    fresh, _ = seed(db, text="Fresh")
    old, claim = seed(db, text="Old")
    seed(db, owner=43, text="Another owner")
    with scoped_context(user_id=42, is_admin=False):
        db.execute_query(
            "UPDATE Claims SET last_modified = ? WHERE id = ?", ("2000-01-01T00:00:00Z", claim), commit=True
        )
        missing, _, _ = db.add_media_with_keywords(
            title="Missing", media_type="text", content="Missing", keywords=None, owner_user_id=42
        )
        assert list_claims_rebuild_media_ids(db, policy="all", after_media_id=fresh, limit=1) == [old]
        assert list_claims_rebuild_media_ids(db, policy="missing") == [missing]
        assert list_claims_rebuild_media_ids(db, policy="stale", stale_days=7, compare_media_last_modified=False) == [
            old,
            missing,
        ]
