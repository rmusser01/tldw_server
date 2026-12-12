"""Verify stored review rule precedence at the claim ingestion boundary."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger

from tldw_Server_API.app.core.Claims_Extraction import claims_notifications, review_assignment
from tldw_Server_API.app.core.Claims_Extraction.ingestion_claims import store_claims
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def review_source(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[MediaDatabase, int]]:
    """Give each backend its own source and rules, scoped to the media owner."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=71, is_admin=False):
        db = MediaDatabase(db_path=str(tmp_path / "claims.db"), client_id="71", backend=backend)
        try:
            media_id, _, _ = db.add_media_with_keywords(
                title="Source", media_type="text", content="A claim.", keywords=None, url="https://example.org/doc"
            )
            yield db, media_id
        finally:
            db.close_connection()


def test_ingestion_skips_invalid_predicates_and_notifies_only_the_match(
    review_source: tuple[MediaDatabase, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    db, media_id = review_source
    monkeypatch.setenv("CLAIMS_JOBS_ENABLED", "false")
    monkeypatch.setattr(claims_notifications, "dispatch_claim_review_notifications", lambda **kwargs: None)
    malformed = ['{"private-marker":', "", "[]", "null", "false", "123", '"private-marker"', "[" * 2000 + "]" * 2000]
    broken_ids = []
    for priority, raw in enumerate(malformed, start=20):
        row = db.create_claim_review_rule(
            user_id="71", priority=priority, predicate_json=raw, reviewer_id=99, review_group="private-group"
        )
        broken_ids.append(row["id"])
    db.create_claim_review_rule(
        user_id="71", priority=5, predicate_json='{"source_domain":"example.org"}', reviewer_id=42
    )
    db.create_claim_review_rule(user_id="71", priority=1, predicate_json="{}", reviewer_id=8)
    warnings = []
    sink = logger.add(warnings.append, level="WARNING", filter=review_assignment.__name__)
    try:
        store_claims(
            db,
            media_id=media_id,
            chunk_texts_by_index={0: "A claim."},
            claims=[{"chunk_index": 0, "claim_text": "A claim."}],
            extractor="heuristic",
            extractor_version="v1",
        )
    finally:
        logger.remove(sink)

    claims = db.list_claims(media_id=media_id)
    assert [(c["reviewer_id"], c["review_group"]) for c in claims] == [(42, None)]
    notifications = db.list_claim_notifications(user_id="71", kind="review_assignment")
    assert [(n["target_user_id"], n["target_review_group"]) for n in notifications] == [("42", None)]
    assert [msg.record["extra"]["rule_id"] for msg in warnings] == broken_ids[::-1]
    for msg in warnings:
        assert "private-" not in str(msg) + repr(msg.record["extra"])
        assert msg.record["exception"] is None


def test_explicit_empty_predicate_still_matches_after_corrupt_rule(review_source: tuple[MediaDatabase, int]) -> None:
    db, media_id = review_source
    db.create_claim_review_rule(user_id="71", priority=10, predicate_json="bad", reviewer_id=99)
    db.create_claim_review_rule(user_id="71", priority=5, predicate_json=" {} ", review_group="fallback")
    assert review_assignment.resolve_claim_review_assignment(db=db, media_id=media_id, extractor=None) == (
        None,
        "fallback",
    )
