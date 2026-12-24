"""Verify that extraction provenance survives storage and routing."""

import pytest

from tldw_Server_API.app.core.Claims_Extraction import ingestion_claims
from tldw_Server_API.app.core.Claims_Extraction.ingestion_claims import extract_claims_for_chunks, store_claims
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


@pytest.mark.integration
def test_store_claims_mixed_extractors_select_their_own_review_rules(tmp_path, monkeypatch):
    """Provider success and fallback within one extraction must route to different reviewers."""
    import json

    from tldw_Server_API.app.core.Claims_Extraction import claims_notifications

    texts = {0: "Paris is the capital of France.", 1: "Lisbon is the capital of Portugal."}
    calls = []

    def provider(*args, **kwargs):
        calls.append(args)
        if len(calls) > 1:
            raise RuntimeError("provider unavailable")
        return json.dumps({"claims": [{"text": texts[0]}]})

    monkeypatch.setattr(ingestion_claims, "chat_api_call", provider, raising=False)
    monkeypatch.setattr(ingestion_claims, "_settings", {"CLAIMS_EXTRACTION_PASSES": 1, "CLAIMS_CONTEXT_WINDOW_CHARS": 0})
    monkeypatch.setattr(claims_notifications, "record_review_assignment_notifications", lambda **kw: [])
    claims = extract_claims_for_chunks(
        [{"text": text, "metadata": {"chunk_index": index}} for index, text in texts.items()],
        extractor_mode="openai",
        max_per_chunk=1,
    )
    assert len(calls) == 2
    assert [claim["extractor_mode"] for claim in claims] == ["llm", "heuristic"]

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="1")
    try:
        db.initialize_db()
        media_id, _, _ = db.add_media_with_keywords(
            title="Capitals", media_type="text", content=" ".join(texts.values()), keywords=None, owner_user_id=1
        )
        for mode, reviewer in [("openai", 41), ("heuristic", 42)]:
            db.create_claim_review_rule(
                user_id="1",
                priority=10,
                predicate_json=json.dumps({"extractor": mode}),
                reviewer_id=reviewer,
                review_group=None,
                active=True,
            )
        inserted = store_claims(db, media_id=media_id, chunk_texts_by_index=texts, claims=claims, extractor="openai")
        rows = db.get_claims_by_media(media_id)
    finally:
        db.close_connection()
    assert inserted == 2
    assert [(row["extractor"], row["reviewer_id"]) for row in rows] == [("openai", 41), ("heuristic", 42)]
