"""Offline checks for the ranking experiment. Newest first is the chronological control."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.tests.Watchlists.test_radar_store import spec

pytestmark = pytest.mark.unit


def papers():
    """Chronological top ten miss the relevant half of the holdout."""
    rows = [
        {
            "id": str(i),
            "title": f"Paper {i}",
            "first_seen": str(100 - i),
            "feedback": "irrelevant" if i < 10 or i >= 23 else "relevant",
        }
        for i in range(25)
    ]
    new = [{"id": str(i), "title": f"Paper {i}", "first_seen": "now", "feedback": None} for i in range(25, 28)]
    vectors = [[1.0, 0.0] if row["feedback"] == "relevant" else [0.0, 1.0] for row in rows]
    return rows, new, vectors + [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]


def test_holdout_never_trains_and_reversing_labels_falls_back():
    """Changing only validation labels must reverse evaluation without fitting those labels."""
    from tldw_Server_API.app.core.Watchlists.academic_ranking import evaluate

    rows, new, vectors = papers()
    result = evaluate(rows, new, vectors, 0)
    assert result["status"] == "ranked"
    assert result["precision_at_10"] == 1 and result["chronological_precision_at_10"] == 0
    assert [p["id"] for p in result["items"]] == ["26", "27", "25"]
    for row in rows[:20]:
        row["feedback"] = "irrelevant" if row["feedback"] == "relevant" else "relevant"
    result = evaluate(rows, new, vectors, 0)
    assert result["status"] == "regressed" and result["items"] == []
    assert result["precision_at_10"] == 0 and result["chronological_precision_at_10"] == 1


def test_reasons_expose_workspace_and_novelty():
    """Workspace affinity breaks a feedback tie. Unseen directions have more novelty."""
    from tldw_Server_API.app.core.Watchlists.academic_ranking import evaluate

    rows, new, vectors = papers()
    vectors = [v + [0.0] for v in vectors]
    vectors[-2:] = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]
    result = evaluate(rows, new, vectors + [[0.0, 0.0, 1.0]], 1)
    first, second, last = result["items"]
    assert first["id"] == "27" and first["workspace_score"] > second["workspace_score"]
    assert first["novelty_score"] > last["novelty_score"]
    assert first["feedback_score"] == second["feedback_score"]


@given(st.lists(st.integers(-100, 100), min_size=3, max_size=3))
def test_bounded_reasons_and_unique_unrated_results(values):
    """Any nonzero finite input keeps membership and scores bounded."""
    from tldw_Server_API.app.core.Watchlists.academic_ranking import evaluate

    rows, new, vectors = papers()
    vectors[-3:] = [[n, 1] for n in values]
    result = evaluate(rows, new, vectors, 0)
    assert sorted(p["id"] for p in result["items"]) == ["25", "26", "27"]
    for item in result["items"]:
        assert item["workspace_score"] is None and all(
            0 <= item[k] <= 1 for k in ("score", "novelty_score", "feedback_score")
        )


@pytest.fixture
def rated(tmp_path, monkeypatch):
    """Persist 25 judgments and three new papers without scheduling provider work."""
    from tldw_Server_API.app.core.DB_Management.research_radar_ranking import RankingStore
    from tldw_Server_API.app.core.Watchlists import academic_ranking

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("RESEARCH_RADAR_RANKING_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_RANKING_MODEL", "local/radar-test")
    monkeypatch.setattr(academic_ranking.academic_monitor, "enabled", lambda: True)
    monkeypatch.setattr(academic_ranking.academic_handoff, "_media_allowed", lambda *args, **kwargs: True)
    db = WatchlistsDatabase.for_user(7)
    store = RadarStore(db)
    wid = db.create_watchlist(name="Papers").id
    monitor = store.create(spec(wid), "test")
    db.set_job_schedule_id(monitor["job_id"], "a")
    row = store.activate(monitor["id"], 1, "a", "2026-10-02T00:00:00+00:00")
    run, _ = store.admit(
        row, {"trigger": "manual", "slot": "manual:start", "generation": "a"}, datetime.now(timezone.utc)
    )
    records = [
        {"provider": "openalex", "record_id": f"W{i}", "aliases": {"openalex": f"W{i}"}, "title": f"Title {i}"}
        for i in range(100, 128)
    ]
    store.save_page(row, run, "openalex", 0, {}, records, baseline=True)
    ledger = RankingStore(db)
    ordered = store.matches(watchlist_id=wid, run_id=None)
    rows, _, vectors = papers()
    for item, judged in zip(ordered, rows, strict=False):
        ledger.vote(wid, item["id"], judged["feedback"])
    lookup = dict(zip([item["title"] for item in ordered], vectors, strict=True))
    lookup["Private research"] = [1.0, 0.0]

    async def embed(owner, model, titles):
        assert owner == "7" and model == "local/radar-test"
        return [lookup[t] for t in titles]

    reader = AsyncMock(side_effect=embed)
    monkeypatch.setattr(academic_ranking, "_embed", reader)
    return ledger, wid, ordered, reader, row


async def test_private_workspace_and_revocation(rated, monkeypatch, tmp_path):
    """Sharing or archiving the selected Workspace must invalidate the result."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking as rank

    ledger, wid, _, reader, _ = rated
    notes = CharactersRAGDB(tmp_path / "notes.db", client_id="7")
    try:
        notes.workspace_store.upsert_workspace("ws", "My workspace")
        notes.workspace_store.add_workspace_source(
            "ws", {"id": "s", "title": "Private research", "selected": True, "media_id": 1, "source_type": "pdf"}
        )
        monkeypatch.setattr(rank.academic_handoff, "_media_allowed", lambda *a, **kw: True)
        private = AsyncMock(return_value=True)
        monkeypatch.setattr(rank.academic_workspace, "workspace_private", private)
        result = await rank.rank(ledger, wid, notes, "ws")
        assert result["workspace_count"] == 1 and result["status"] == "ranked"
        assert "Private research" not in str(result)
        private.side_effect = [True, False]
        with pytest.raises(KeyError):
            await rank.rank(ledger, wid, notes, "ws")
        notes.workspace_store.upsert_workspace("ws", "My workspace", archived=True)
        with pytest.raises(KeyError):
            await rank.rank(ledger, wid, notes, "ws")
        assert reader.await_count == 2
    finally:
        notes.close_connection()


async def test_own_copy_of_a_tested_paper_is_not_workspace_evidence(rated, monkeypatch, tmp_path):
    """An imported copy often has another title, so it matched its own paper and inflated the score."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking as rank

    ledger, wid, ordered, reader, _ = rated
    notes = CharactersRAGDB(tmp_path / "notes.db", client_id="7")
    try:
        notes.workspace_store.upsert_workspace("ws", "My workspace")
        for media, title in ((1, "Title 100 (author manuscript).pdf"), (2, "Private research")):
            notes.workspace_store.add_workspace_source(
                "ws",
                {"id": f"s{media}", "title": title, "selected": True, "media_id": media, "source_type": "pdf"},
            )
        ledger._sql(None, "INSERT INTO radar_imports VALUES (?,?,1,NULL,NULL)", ordered[0]["work_id"])
        monkeypatch.setattr(rank.academic_workspace, "workspace_private", AsyncMock(return_value=True))
        result = await rank.rank(ledger, wid, notes, "ws")
        assert result["workspace_count"] == 1
        assert reader.await_args.args[2][-1] == "Private research"
    finally:
        notes.close_connection()


async def test_reset_during_scoring_and_purge(rated):
    """Only a current snapshot can be displayed. No profile survives last-membership purge."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking as rank

    ledger, wid, ordered, reader, row = rated
    embed = reader.side_effect

    async def reset(*args):
        ledger.reset(wid)
        return await embed(*args)

    reader.side_effect = reset
    with pytest.raises(RuntimeError, match="stale"):
        await rank.rank(ledger, wid, None, None)
    assert (await rank.rank(ledger, wid, None, None))["status"] == "insufficient"
    ledger.vote(wid, ordered[0]["id"], "relevant")
    store = RadarStore(ledger.db)
    store.change(row["id"], 1, row["spec"], "deleted")
    store.purge(row["id"], 2)
    assert ledger.reset(wid) == 0


@pytest.mark.parametrize("bad", [None, [], [[0.0, 0.0]] * 28, [[float("nan"), 0.0]] * 28, [[1.0, 0.0]] * 27 + [[1.0]]])
async def test_embedding_outage_or_malformed_result_falls_back(rated, bad):
    """A failed batch cannot silently supply a new ordering."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking as rank

    ledger, wid, _, reader, _ = rated
    reader.side_effect = RuntimeError("private model error") if bad is None else None
    reader.return_value = bad
    result = await rank.rank(ledger, wid, None, None)
    assert result["status"] == "unavailable" and not result["items"] and "private" not in str(result)


async def test_local_service_bypasses_shared_cache(monkeypatch):
    """Provider selection and owner scope are server controlled."""
    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.Watchlists.academic_ranking import _embed

    service = AsyncMock(return_value=[[1.0, 2.0]])
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", service)
    assert await _embed("7", "local/test", ["Title"]) == [[1.0, 2.0]]
    service.assert_awaited_once_with(
        texts=["Title"],
        provider="huggingface",
        model_id="local/test",
        metadata={"user_id": "7"},
        cache_scope_sensitive=True,
    )


@pytest.mark.parametrize("outage", [False, True])
async def test_revocation_during_ranking_without_workspace_discards_result(rated, monkeypatch, outage):
    """The endpoint's Media grant remains necessary even without a Workspace."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking as rank

    ledger, wid, _, reader, _ = rated
    allowed = True
    monkeypatch.setattr(rank.academic_handoff, "_media_allowed", lambda *a, **kw: allowed)
    embed = reader.side_effect

    async def revoke(*args):
        nonlocal allowed
        allowed = False
        if outage:
            raise RuntimeError("model unavailable")
        return await embed(*args)

    reader.side_effect = revoke
    with pytest.raises(PermissionError):
        await rank.rank(ledger, wid, None, None)


async def test_title_inputs_reach_only_the_in_process_engine(monkeypatch):
    """Even with global remote options, the Radar call must not select a hosted embedding API."""
    from tldw_Server_API.app.core.Embeddings import engine_execution
    from tldw_Server_API.app.core.Watchlists.academic_ranking import _embed

    monkeypatch.setenv("LLM_EMBEDDINGS_NATIVE_HTTP_HUGGINGFACE", "1")
    engine = AsyncMock(return_value=[[1.0, 0.0]])
    monkeypatch.setattr(engine_execution, "run_engine_embeddings", engine)
    assert await _embed("7", "sentence-transformers/all-MiniLM-L6-v2", ["A title"]) == [[1.0, 0.0]]
    engine.assert_awaited_once()


async def test_one_class_and_no_candidates_never_spend_a_batch(rated):
    """Ratings must distinguish useful work and a ranking needs an unrated candidate."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking as rank

    ledger, wid, rows, reader, _ = rated
    for item in rows[20:25]:
        ledger.vote(wid, item["id"], "relevant")
    assert (await rank.rank(ledger, wid, None, None))["status"] == "insufficient"
    for item in rows[25:]:
        ledger.vote(wid, item["id"], "irrelevant")
    assert (await rank.rank(ledger, wid, None, None))["status"] == "no_candidates"
    reader.assert_not_awaited()


def test_bound_top_ten_and_stable_ties():
    """Fifty identical candidate vectors keep date order and expose only ten results."""
    from tldw_Server_API.app.core.Watchlists.academic_ranking import evaluate

    rows, _, vectors = papers()
    candidates = [{"id": str(i), "title": f"candidate {i}", "feedback": None} for i in range(50)]
    report = evaluate(rows, candidates, vectors[:25] + [[1.0, 0.0]] * 50, 0)
    assert [r["id"] for r in report["items"]] == [str(i) for i in range(10)]


@pytest.mark.parametrize("model", ["", "openai:text-embedding-3-small", "https://example.invalid/model", "../test"])
def test_model_must_be_an_operator_selected_local_identifier(monkeypatch, model):
    """A provider override or arbitrary endpoint cannot enable the experiment."""
    from tldw_Server_API.app.core.Watchlists import academic_ranking as rank

    monkeypatch.setattr(rank.academic_monitor, "enabled", lambda: True)
    monkeypatch.setenv("RESEARCH_RADAR_RANKING_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_RANKING_MODEL", model)
    assert not rank.enabled()
