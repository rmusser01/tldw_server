"""Four-way Studio admission must preserve rendering, privacy and bounded worker state."""

import json
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.bootstrap import (
    AdmissionConflict,
    summary_metrics,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation import freeze_ablation


@pytest.fixture
def experiment(prompt_studio_dual_backend_db):
    """Create a reviewed experiment with native numeric types and non-ASCII answer text."""
    backend, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Storage", user_id="7")["id"]
    signature = db.create_signature(project, "Owner", input_schema=[], output_schema=[{"name": "owner"}])
    original = db.create_prompt(project, "Review", user_prompt="Assign {{q}}", signature_id=signature["id"])
    rewrite = db.create_prompt_version(
        original["id"], user_prompt="Who owns {{q}}?", change_description="Clarify", frozen_signature=signature
    )
    ids = []
    for i in range(6):
        inputs = {"q": str(i), "unused": {"z": 1.0, "a": 1}}
        row = db.create_reviewed_case(
            project,
            {"name": str(i), "inputs": inputs, "expected_outputs": {"response": "私的な回答"}},
            {
                "grading_mode": "exact_response",
                "source_prompt_id": original["id"],
                "capture_uuid": str(uuid4()),
                "observed_output": "John",
                "run_inputs": inputs,
                "provider": "local",
                "model": "test",
            },
            creator="7",
            limit=10,
        )
        ids.append(row["id"])
    snapshot = freeze_ablation(
        original=db.get_prompt(original["id"]),
        rewrite=db.get_prompt(rewrite["id"]),
        signatures={p["signature_id"]: db.get_signature(p["signature_id"]) for p in (original, rewrite)},
        cases=db.get_test_cases_by_ids(ids),
        actor="7",
        program_enabled=False,
        config={"model_config": {"provider": "ollama", "model": "test"}},
    )
    # PostgreSQL JSONB may already have reordered inputs before the freeze.
    snapshot["cases"][str(ids[0])]["inputs"]["unused"] = {"z": 1.0, "a": 1}
    fields = {
        "project_id": project,
        "initial_prompt_id": original["id"],
        "name": "Compare",
        "optimizer_type": "bootstrap",
    }
    return (
        backend,
        db,
        {
            "snapshot": snapshot,
            "actor": "7",
            "key": "test",
            "digest": "digest",
            "create_fields": fields,
            "case_ids": ids,
        },
    )


def test_admission_round_trip_and_private_summary(experiment):
    """A receipt reopens with the frozen report, while list and sync only carry aggregate counts."""
    backend, db, args = experiment
    snapshot = args["snapshot"]
    preview = snapshot["preview"]
    project = args["create_fields"]["project_id"]
    original, rewrite = preview["initial_prompt_id"], preview["rewrite_prompt_id"]
    with db.bootstrap.selection(project, original, args["case_ids"], rewrite_prompt_id=rewrite):
        saved = db.bootstrap.admit(**args)
    opt_id = saved["id"]
    restored = db.get_bootstrap_state(opt_id)
    assert restored["snapshot"] == snapshot
    assert restored["snapshot"]["preview"]["examples"] == snapshot["demonstrations"]
    assert restored["variant_ids"] == {
        "original": original,
        "rewrite": rewrite,
        "original_examples": None,
        "rewrite_examples": None,
    }
    assert (restored["version"], restored["attempt"], restored["lease"], restored["provider_succeeded"]) == (
        1,
        -1,
        None,
        False,
    )
    report = db.get_optimization(opt_id)["final_metrics"]["held_out"]
    assert report["examples"] == snapshot["demonstrations"]
    assert len(report["rows"]) == 2
    assert restored["sides"] == {
        str(row["case_id"]): {key: {"outcome": "not_run"} for key in row["cells"]} for row in report["rows"]
    }
    for row in report["rows"]:
        assert row["cells"].keys() == restored["variant_ids"].keys()
        assert all(cell["outcome"] == "not_run" for cell in row["cells"].values())

    raw, checkpoint = db._execute(
        "SELECT holdout_snapshot, holdout_checkpoint FROM prompt_studio_optimizations WHERE id = ?", (opt_id,)
    ).fetchone()
    if backend == "sqlite":
        assert "私的な回答" not in raw
        raw = db._execute(
            "SELECT frozen FROM prompt_studio_ablation_snapshots WHERE optimization_id=? AND optimization_uuid=?",
            (opt_id, saved["uuid"]),
        ).fetchone()[0]
    assert "examples" not in json.loads(raw)["preview"]
    assert '"unused":{"z":1.0,"a":1}' in raw and "私的な回答" in raw
    assert "私的な回答" not in checkpoint and "snapshot" not in json.loads(checkpoint)
    summary = {
        "held_out": {
            "protocol": "studio_ablation_v1",
            "raw_count": 6,
            "eligible_count": 6,
            "training_count": 4,
            "held_out_count": 2,
            "complete_count": 0,
            "evaluation_count": 8,
            "recommended_prompt_id": original,
            "decision_reason": "pending",
        }
    }
    listed = db.list_optimizations(project_id=project)["optimizations"][0]
    assert listed["final_metrics"] == summary
    assert summary_metrics({"held_out": {**report, "extra": "private"}, "raw": "private"}) == summary
    if backend == "sqlite":
        payload = db._execute(
            "SELECT payload FROM sync_log WHERE entity_uuid = ? AND operation = 'update'", (saved["uuid"],)
        ).fetchone()
        assert json.loads(payload[0])["final_metrics"] == summary


@pytest.mark.parametrize("prompt_studio_dual_backend_db", ["postgres"], indirect=True)
def test_both_sources_and_signatures_are_locked(experiment):
    """A concurrent PostgreSQL writer cannot take either source or signature during admission."""
    _, db, args = experiment
    project = args["create_fields"]["project_id"]
    preview = args["snapshot"]["preview"]

    def available():
        with db.backend.transaction() as conn:
            prompts = conn.execute(
                "SELECT id FROM prompt_studio_prompts WHERE project_id = %s FOR UPDATE SKIP LOCKED", (project,)
            ).fetchall()
            signatures = conn.execute(
                "SELECT id FROM prompt_studio_signatures WHERE project_id = %s FOR UPDATE SKIP LOCKED", (project,)
            ).fetchall()
            return len(prompts), len(signatures)

    with db.bootstrap.selection(
        project, preview["rewrite_prompt_id"], args["case_ids"], rewrite_prompt_id=preview["initial_prompt_id"]
    ):
        assert available() == (0, 0)
    assert available() == (2, 2)


@pytest.mark.parametrize(
    "problem", ["snapshot", "report", "terminal", "checkpoint", "protocol", "mismatch", "not_ready", "nonfinite"]
)
def test_invalid_admission_writes_nothing(experiment, problem):
    """Catch boundary violations before the INSERT, even when the caller catches inside selection."""
    _, db, args = experiment
    snapshot = args["snapshot"]
    preview = snapshot["preview"]
    expected = "experiment_too_large"
    if problem == "snapshot":
        snapshot["sources"]["original"]["user_prompt"] = "字" * 2_800_000
    elif problem == "report":
        snapshot["demonstrations"][0]["outputs"]["response"] = "字" * 350_000
    elif problem == "terminal":
        # The pending report fits, but 800 completed cells with run IDs and scores would overflow.
        preview["held_out_ids"] = list(range(1, 201))
        snapshot["graders"] = {str(i): "exact_response" for i in preview["held_out_ids"]}
        preview["examples"][0]["outputs"]["response"] = "x" * 960_000
    elif problem == "checkpoint":
        # Beyond the current 200 held-out groups, checkpoint capacity limits any future expansion.
        preview["held_out_ids"] = list(range(1, 501))
        snapshot["graders"] = {str(i): "exact_response" for i in preview["held_out_ids"]}
    elif problem in ("protocol", "mismatch"):
        snapshot["protocol"] = "unknown"
        if problem == "protocol":
            preview["protocol"] = "unknown"
        expected = "unsupported_protocol"
    elif problem == "not_ready":
        preview["ready"] = False
        expected = "preview_not_ready"
    else:
        snapshot["cases"][str(args["case_ids"][0])]["inputs"]["q"] = float("nan")
        expected = None
    project = args["create_fields"]["project_id"]
    with db.bootstrap.selection(project, preview["initial_prompt_id"], args["case_ids"]):
        with pytest.raises(ValueError if problem == "nonfinite" else AdmissionConflict, match=expected):
            db.bootstrap.admit(**args)
    assert db.list_optimizations(project_id=project)["pagination"]["total"] == 0


@pytest.mark.parametrize("prompt_studio_dual_backend_db", ["sqlite"], indirect=True)
def test_private_snapshot_refuses_identity_drift_and_keeps_inline_history(experiment):
    """Never associate a new UUID with old private data, and retain old inline jobs."""
    _, db, args = experiment
    preview = args["snapshot"]["preview"]
    with db.bootstrap.selection(
        args["create_fields"]["project_id"],
        preview["initial_prompt_id"],
        args["case_ids"],
        rewrite_prompt_id=preview["rewrite_prompt_id"],
    ):
        record = db.bootstrap.admit(**args)
    oid = record["id"]
    with db.transaction() as conn:
        raw = conn.execute(
            "SELECT frozen FROM prompt_studio_ablation_snapshots WHERE optimization_id=?", (oid,)
        ).fetchone()[0]
        conn.execute(
            "UPDATE prompt_studio_ablation_snapshots SET optimization_uuid=? WHERE optimization_id=?",
            (str(uuid4()), oid),
        )
    with pytest.raises(ValueError, match="snapshot"):
        db.get_bootstrap_state(oid)
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_optimizations SET holdout_snapshot=? WHERE id=?", (raw, oid))
    assert db.get_bootstrap_state(oid)["snapshot"] == args["snapshot"]
    with db.transaction() as conn:
        conn.execute("DELETE FROM prompt_studio_optimizations WHERE id=?", (oid,))
        assert not conn.execute(
            "SELECT 1 FROM prompt_studio_ablation_snapshots WHERE optimization_id=?", (oid,)
        ).fetchone()


@pytest.mark.parametrize("prompt_studio_dual_backend_db", ["sqlite"], indirect=True)
def test_snapshot_and_receipt_share_one_transaction(experiment, monkeypatch):
    """A failed acceptance leaves neither a recoverable job nor its private examples."""
    _, db, args = experiment
    preview = args["snapshot"]["preview"]

    def accept():
        with db.bootstrap.selection(
            args["create_fields"]["project_id"],
            preview["initial_prompt_id"],
            args["case_ids"],
            rewrite_prompt_id=preview["rewrite_prompt_id"],
        ):
            return db.bootstrap.admit(**args)

    def fail_after_freeze(*_args, **_kwargs):
        assert db._execute("SELECT COUNT(*) FROM prompt_studio_ablation_snapshots", ()).fetchone()[0] == 1
        raise RuntimeError("interrupted acceptance")

    with monkeypatch.context() as patch:
        patch.setattr(db, "update_optimization", fail_after_freeze)
        with pytest.raises(RuntimeError, match="interrupted acceptance"):
            accept()
    db.close_connection()
    assert db._execute("SELECT COUNT(*) FROM prompt_studio_ablation_snapshots", ()).fetchone()[0] == 0
    assert db.list_optimizations(project_id=args["create_fields"]["project_id"])["pagination"]["total"] == 0
    oid = accept()["id"]
    db.close_connection()
    assert db.get_bootstrap_state(oid)["snapshot"] == args["snapshot"]
