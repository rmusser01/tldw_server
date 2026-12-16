"""Report contracts for saved Prompt Studio evaluations."""

import csv
import json
from io import StringIO
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.test_runs import AblationRunParams
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.evaluation_reports import ReportManager


def _evaluation(db, runs, metrics=None):
    project = db.create_project(name="Reports", user_id="1")
    pid = project["id"]
    prompt = db.create_prompt(project_id=pid, name="Greeting", user_prompt="Say hello.")
    case = db.create_test_case(project_id=pid, name="Hello", inputs={}, expected_outputs={"response": "hello"})
    evaluation = db.create_evaluation(project_id=pid, prompt_id=prompt["id"], aggregate_metrics=metrics)
    if runs:
        ids = [
            db.create_test_run(
                project_id=pid, prompt_id=prompt["id"], test_case_id=case["id"], inputs={}, **{"outputs": {}, **run}
            )["id"]
            for run in runs
        ]
        db.update_evaluation(evaluation["id"], {"test_run_ids": ids, "status": "completed"})
    return evaluation["id"]


@pytest.mark.integration
def test_report_renders_the_same_persisted_runs_in_all_formats(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    eid = _evaluation(
        db,
        [
            {
                "model_name": "fast",
                "model_params": {"provider": "local"},
                "scores": {"accuracy": 0.0},
                "tokens_used": 7,
            },
            {"model_name": "slow", "error_message": "timed out"},
        ],
        {"average_score": 0.25, "passed": 0},
    )
    reports = ReportManager(db)
    text = reports.generate_report(eid)
    assert "Total Tests: 2" in text and "Successful Tests: 1" in text and "Success Rate: 50.0%" in text
    assert "Overall Score: 0.250" in text
    assert "fast" in text and "slow" in text and "timed out" in text and "Hello" in text
    rows = list(csv.DictReader(StringIO(reports.generate_report(eid, "csv"))))
    assert [(r["model"], r["success"], r["error"]) for r in rows] == [("fast", "Yes", ""), ("slow", "No", "timed out")]
    assert (rows[0]["provider"], rows[0]["score_accuracy"], rows[0]["tokens_used"]) == ("local", "0.0", "7")
    report = json.loads(reports.generate_report(eid, "json"))
    assert report["summary"] == {"total_tests": 2, "successful_tests": 1, "success_rate": 50, "overall_score": 0.25}
    assert report["metrics"]["passed"] == 0
    assert [(r["model"], r["success"], r["error"]) for r in report["test_runs"]] == [
        ("fast", True, None),
        ("slow", False, "timed out"),
    ]
    assert report["test_runs"][0]["test_case"] == "Hello"


@pytest.mark.integration
def test_report_handles_null_fields(isolated_db):
    eid = _evaluation(isolated_db, [])
    reports = ReportManager(isolated_db)
    report = json.loads(reports.generate_report(eid, "json"))
    assert report["metrics"] == {} and report["test_runs"] == []
    assert "Total Tests: 0" in reports.generate_report(eid)
    assert reports.generate_report(eid, "csv") == ""


@pytest.mark.integration
def test_report_recognizes_runner_errors_and_ungraded_scores(isolated_db):
    eid = _evaluation(
        isolated_db,
        [
            {"model_name": "one", "outputs": {"error": "offline"}},
            {
                "model_name": "two",
                "scores": {"program_eval_success": False},
                "outputs": {"program_eval": {"error": "exit"}},
            },
            {"model_name": "three", "scores": {"sample_error": True}},
        ],
        {"average_score": None},
    )
    reports = ReportManager(isolated_db)
    report = json.loads(reports.generate_report(eid, "json"))
    assert report["summary"]["successful_tests"] == 0
    assert report["summary"]["overall_score"] is None
    assert [row["error"] for row in report["test_runs"]][:2] == ["offline", "exit"]
    assert "Overall Score: 0" not in reports.generate_report(eid)


@pytest.mark.integration
def test_reports_accept_previously_serialized_values(isolated_db, monkeypatch):
    # The current writer requires a mapping. Replay the older serialized form at the read boundary.
    eid = _evaluation(isolated_db, [{"model_name": "legacy", "scores": {"quality": 0.75}}])
    read_runs = isolated_db.get_report_runs

    def legacy_runs(project_id, run_ids):
        return [dict(run, scores=json.dumps(run["scores"])) for run in read_runs(project_id, run_ids)]

    monkeypatch.setattr(isolated_db, "get_report_runs", legacy_runs)
    db = isolated_db
    ids = db.get_evaluation(eid)["test_run_ids"]
    db.update_evaluation(
        eid, {"test_run_ids": json.dumps(ids), "aggregate_metrics": json.dumps({"overall_score": 0.75})}
    )
    report = json.loads(ReportManager(db).generate_report(eid, "json"))
    assert report["summary"]["overall_score"] == 0.75
    assert report["test_runs"][0]["scores"] == {"quality": 0.75}


@pytest.mark.integration
def test_missing_renderer_does_not_return_a_stale_pdf(isolated_db, tmp_path, monkeypatch):
    eid = _evaluation(isolated_db, [])
    monkeypatch.chdir(tmp_path)
    old = tmp_path / f"evaluation_{eid}_report.pdf"
    old.write_bytes(b"old")
    reports = ReportManager(isolated_db)
    monkeypatch.setattr(reports.generator, "_ensure_matplotlib", lambda: False)
    with pytest.raises(RuntimeError, match="[Mm]atplotlib"):
        reports.generate_report(eid, "pdf")
    assert old.read_bytes() == b"old"


@pytest.mark.integration
def test_render_failure_after_first_page_preserves_destination(tmp_path, isolated_db, monkeypatch):
    pytest.importorskip("matplotlib")
    eid = _evaluation(isolated_db, [])
    old = tmp_path / "report.pdf"
    old.write_bytes(b"previous")
    reports = ReportManager(isolated_db)

    def fail(*args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(reports.generator, "_create_performance_page", fail)
    with pytest.raises(OSError, match="disk unavailable"):
        reports.generator.generate_visual_report({"evaluation_id": eid}, str(old))
    assert list(tmp_path.iterdir()) == [old]
    assert old.read_bytes() == b"previous"


@pytest.mark.integration
def test_matching_evaluation_ids_generate_independent_closed_pdfs(tmp_path, isolated_db):
    pytest.importorskip("matplotlib")
    eid = _evaluation(isolated_db, [{"model_name": "one", "scores": {"outcome": "ungraded"}}])
    first = Path(ReportManager(isolated_db).generate_report(eid, "pdf", output_dir=tmp_path))
    original = first.read_bytes()
    isolated_db.update_evaluation(eid, {"aggregate_metrics": {"average_score": 0.5}})
    second = Path(ReportManager(isolated_db).generate_report(eid, "pdf", output_dir=tmp_path))
    assert {first, second} == set(tmp_path.iterdir()) and first != second
    assert original == first.read_bytes() != second.read_bytes()
    for path in [first, second]:
        assert path.read_bytes().startswith(b"%PDF") and path.read_bytes().rstrip().endswith(b"%%EOF")


@pytest.mark.integration
def test_report_run_batches_preserve_order_and_project(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    eid = _evaluation(db, [{"model_name": "a"}, {"model_name": "b"}])
    evaluation = db.get_evaluation(eid)
    project_id = evaluation["project_id"]
    first, second = evaluation["test_run_ids"]
    # Span a batch boundary with stale references and repeat one ID.
    ids = [second, *range(-500, 0), first, second]
    assert [r["id"] for r in db.get_report_runs(project_id, ids)] == [second, first]
    assert db.get_report_runs(project_id + 1, ids) == []


@pytest.mark.integration
def test_evaluation_report_keeps_experiment_runs_out_of_ordinary_history(prompt_studio_dual_backend_db):
    """Use the same ordinary run selection for a report and a project history page."""
    _, db = prompt_studio_dual_backend_db
    eid = _evaluation(db, [
        {"model_name": "ordinary"},
        {"model_name": "experiment", "model_params": AblationRunParams(ablation={"revision": 1})},
        {"model_name": "grade-only", "model_params": AblationRunParams()},
    ])
    saved = db.get_evaluation(eid)
    ids = saved["test_run_ids"]
    history = db.list_test_runs(saved["project_id"])["test_runs"]
    assert [row["id"] for row in history] == ids[:1]
    rows = db.get_report_runs(saved["project_id"], ids)
    assert [row["id"] for row in rows] == ids[:1]
