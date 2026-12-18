"""Persistence contract for optional Prompt Studio test-case outputs on both backends."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("bulk", [False, True], ids=["single", "bulk"])
def test_created_outputs_distinguish_empty_objects_from_absence(prompt_studio_dual_backend_db, bulk):
    _, db = prompt_studio_dual_backend_db
    project_id = db.create_project("Output presence")["id"]
    cases = [
        {"name": "omitted", "inputs": {}},
        {"name": "null", "inputs": {}, "expected_outputs": None, "actual_outputs": None},
        {"name": "expected only", "inputs": {}, "expected_outputs": {}},
        {"name": "actual only", "inputs": {}, "actual_outputs": {}},
        {"name": "populated", "inputs": {}, "expected_outputs": {"answer": 0}, "actual_outputs": {"answer": 1}},
    ]
    if bulk:
        created = db.create_bulk_test_cases(project_id, cases)
    else:
        created = [db.create_test_case(project_id, **case) for case in cases]

    for case, row in zip(cases, created, strict=True):
        expected = (case.get("expected_outputs"), case.get("actual_outputs"))
        assert (row["expected_outputs"], row["actual_outputs"]) == expected
        persisted = db.get_test_case(row["id"])
        assert (persisted["expected_outputs"], persisted["actual_outputs"]) == expected
    assert db.get_test_case_stats(project_id)["with_expected"] == 2


def test_updated_outputs_preserve_omitted_fields_and_support_clearing(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project_id = db.create_project("Output updates")["id"]
    case_id = db.create_test_case(project_id, "editable", inputs={})["id"]
    legacy_id = db.create_test_case(project_id, "existing null", inputs={})["id"]
    transitions = [
        ({"actual_outputs": {}}, (None, {}), 0),
        ({"expected_outputs": {}}, ({}, {}), 1),
        ({"description": "keep both outputs"}, ({}, {}), 1),
        ({"expected_outputs": {"answer": 2}, "actual_outputs": {"answer": 3}}, ({"answer": 2}, {"answer": 3}), 1),
        ({"expected_outputs": None}, (None, {"answer": 3}), 0),
        ({"actual_outputs": None}, (None, None), 0),
    ]
    for changes, expected, count in transitions:
        updated = db.update_test_case(case_id, changes)
        assert (updated["expected_outputs"], updated["actual_outputs"]) == expected
        persisted = db.get_test_case(case_id)
        assert (persisted["expected_outputs"], persisted["actual_outputs"]) == expected
        assert db.get_test_case_stats(project_id)["with_expected"] == count
    legacy = db.get_test_case(legacy_id)
    assert (legacy["expected_outputs"], legacy["actual_outputs"]) == (None, None)
