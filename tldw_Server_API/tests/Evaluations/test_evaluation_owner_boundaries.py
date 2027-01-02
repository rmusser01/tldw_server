"""Cross-account regression tests on a deliberately shared evaluation store."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_rag_pipeline as api
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase


@pytest.fixture
def shared(tmp_path):
    return EvaluationsDatabase(str(tmp_path / "shared.db"))


def test_dataset_owner_alias_and_foreign_delete(shared):
    key = shared.create_dataset("private", [{"input": "example"}], created_by="user_7")
    assert shared.get_dataset(key, created_by="8") is None
    assert not shared.list_datasets(created_by="8")[0]
    assert not shared.delete_dataset(key, created_by="8")
    with pytest.raises(ValueError):
        shared.delete_dataset(key, created_by=" ")
    assert shared.get_dataset(key, created_by="7")["name"] == "private"


@pytest.mark.parametrize("owner", ["7", None])
def test_same_preset_name_stays_separate_for_each_owner(shared, owner):
    assert shared.upsert_pipeline_preset("default", {"v": 1}, user_id=owner)
    assert shared.upsert_pipeline_preset("default", {"v": 2}, user_id="8")
    assert shared.get_pipeline_preset("default", user_id=owner)["config"] == {"v": 1}
    assert shared.upsert_pipeline_preset("default", {"v": 3}, user_id="user_7" if owner else None)
    assert shared.get_pipeline_preset("default", user_id=owner)["config"] == {"v": 3}
    assert shared.get_pipeline_preset("default", user_id="8")["config"] == {"v": 2}


@pytest.mark.asyncio
async def test_saving_a_preset_leaves_another_owners_preset_alone(shared, monkeypatch):
    shared.upsert_pipeline_preset("default", {"v": 1}, user_id="7")
    monkeypatch.setattr(
        api._unified_evaluation_service,
        "get_unified_evaluation_service_for_user",
        lambda _: SimpleNamespace(db=shared),
    )
    saved = await api.create_or_update_pipeline_preset(
        api.PipelinePresetCreate(name="default", config={"v": 2}),
        SimpleNamespace(id=8),
    )
    assert saved.config == {"v": 2}
    assert shared.get_pipeline_preset("default", user_id="7")["config"] == {"v": 1}


def test_all_evaluation_read_fallbacks_respect_owner(shared):
    key = shared.create_evaluation(name="a", eval_type="geval", eval_spec={}, created_by="7")
    assert shared.get_unified_evaluation(key, user_id="8") is None
    assert shared.get_unified_evaluation(key, user_id="user_7")["name"] == "a"


def test_unified_write_rejects_other_owner_and_preserves_original(shared):
    assert shared.store_unified_evaluation("one", "a", "geval", {}, {}, user_id="7")
    assert not shared.store_unified_evaluation("one", "b", "geval", {}, {}, user_id="8")
    assert shared.get_unified_evaluation("one", user_id="8") is None
    assert shared.get_unified_evaluation("one", user_id="7")["user_id"] == "7"
    assert shared.store_unified_evaluation("one", "c", "geval", {}, {}, user_id="user_7")


@pytest.mark.parametrize("layout", ["legacy", "migrated", "current"])
def test_result_cannot_shadow_another_creator(tmp_path, monkeypatch, layout):
    from tldw_Server_API.app.core.DB_Management.migrations_v5_unified_evaluations import (
        migrate_to_unified_evaluations,
    )

    with monkeypatch.context() as setup:
        if layout != "current":
            setup.setattr(EvaluationsDatabase, "_apply_migrations", lambda self, **_kwargs: None)
        shared = EvaluationsDatabase(str(tmp_path / "migration.db"))
    key = shared.create_evaluation(name="existing", eval_type="geval", eval_spec={}, created_by="7")
    if layout == "migrated":
        assert migrate_to_unified_evaluations(str(shared.db_path))
    assert shared._use_unified_table() == (layout != "legacy")
    assert not shared.store_unified_evaluation(key, "other", "geval", {}, {}, user_id=None)
    assert not shared.store_unified_evaluation(key, "other", "geval", {}, {}, user_id="8")
    assert shared.store_unified_evaluation(key, "own", "geval", {}, {}, user_id="7")
    stored = shared.get_unified_evaluation(key, user_id="7")
    assert stored["evaluation_type"] == "geval"
    if layout != "legacy":
        assert stored["name"] == "own"
    assert shared.get_unified_evaluation(key, user_id="8") is None
