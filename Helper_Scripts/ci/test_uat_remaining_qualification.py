"""Self-tests for the temporary remaining-UAT observer; no application imports."""

import json
import unittest
from types import SimpleNamespace

from Helper_Scripts.ci.uat_remaining_qualification import Observer, identity, positive, summarize


class QualificationReportTests(unittest.TestCase):
    def test_parameter_values_do_not_change_identity_or_escape_into_report(self):
        item = SimpleNamespace(
            nodeid="tests/test_contract.py::TestContract::test_value[private::payload]",
            originalname="test_value",
            cls=type("TestContract", (), {}),
            callspec=SimpleNamespace(indices={"backend": 1, "value": 2}),
        )
        first = identity(item)
        item.nodeid = "tests/test_contract.py::TestContract::test_value[new-uuid]"
        self.assertEqual(first, identity(item))
        self.assertNotIn("private", json.dumps(first))
        self.assertNotIn("payload", json.dumps(first))
        self.assertEqual(first["classes"], ["TestContract"])
        item.callspec.indices["value"] = 3
        self.assertNotEqual(first, identity(item))

    def test_only_three_positive_phases_without_xfail_are_positive(self):
        row = {
            "phases": dict.fromkeys(("setup", "call", "teardown"), "passed"),
            "wasxfail": False,
            "duplicatePhases": False,
        }
        self.assertTrue(positive(row))
        for phase in ("setup", "call", "teardown"):
            changed = {**row, "phases": {**row["phases"], phase: "skipped"}}
            self.assertFalse(positive(changed))
        self.assertFalse(positive({**row, "wasxfail": True}))
        self.assertFalse(positive({**row, "duplicatePhases": True}))
        self.assertFalse(positive({**row, "phases": {"call": "passed"}}))

    def test_skips_and_xpasses_remain_visible_and_unqualified(self):
        rows = [
            {
                "phases": dict.fromkeys(("setup", "call", "teardown"), "passed"),
                "wasxfail": False,
                "duplicatePhases": False,
            },
            {"phases": {"setup": "skipped", "teardown": "passed"}, "wasxfail": False, "duplicatePhases": False},
            {
                "phases": dict.fromkeys(("setup", "call", "teardown"), "passed"),
                "wasxfail": True,
                "duplicatePhases": False,
            },
        ]
        result = summarize(rows)
        self.assertEqual(
            result, {"selected": 3, "positive": 1, "skipped": 1, "xfailOrXpass": 1, "incompleteOrFailed": 0}
        )

    def test_empty_xfail_reason_and_duplicate_teardown_are_rejected(self):
        observer = Observer()
        node = "tests/test_contract.py::test_value"
        observer.rows[node] = {"phases": {}, "wasxfail": False, "duplicatePhases": False}
        for phase in ("setup", "call", "teardown"):
            observer.pytest_runtest_logreport(SimpleNamespace(nodeid=node, when=phase, outcome="passed", skipped=False))
        self.assertTrue(positive(observer.rows[node]))
        observer.pytest_runtest_logreport(
            SimpleNamespace(nodeid=node, when="teardown", outcome="passed", skipped=False, wasxfail="")
        )
        self.assertTrue(observer.rows[node]["wasxfail"])
        self.assertTrue(observer.rows[node]["duplicatePhases"])
        self.assertFalse(positive(observer.rows[node]))

    def test_xfail_exception_representation_is_not_assumed_to_be_skip_tuple(self):
        observer = Observer()
        node = "tests/test_contract.py::test_value"
        observer.rows[node] = {"phases": {}, "wasxfail": False, "duplicatePhases": False}
        observer.pytest_runtest_logreport(
            SimpleNamespace(
                nodeid=node,
                when="call",
                outcome="skipped",
                skipped=True,
                wasxfail="",
                longrepr=SimpleNamespace(message="private failure payload"),
            )
        )
        self.assertTrue(observer.rows[node]["wasxfail"])
        self.assertEqual(len(observer.rows[node]["skipReasonSHA"]), 64)
        self.assertNotIn("private failure payload", json.dumps(observer.rows[node]))

    def test_skip_or_xfail_cannot_hide_failed_missing_or_duplicate_teardown(self):
        rows = []
        for expected in (False, True):
            for phases in (
                {"setup": "skipped", "teardown": "failed"},
                {"setup": "skipped"},
                {"setup": "passed", "call": "skipped"},
            ):
                rows.append({"phases": phases, "wasxfail": expected, "duplicatePhases": False})
        rows.append({"phases": {"setup": "skipped", "teardown": "passed"}, "wasxfail": False, "duplicatePhases": True})
        self.assertEqual(
            summarize(rows), {"selected": 7, "positive": 0, "skipped": 0, "xfailOrXpass": 0, "incompleteOrFailed": 7}
        )


if __name__ == "__main__":
    unittest.main()
