"""Pure admission controls; no browser, app, dependency or service is started."""

import copy
import importlib.util
import itertools
import unittest
from pathlib import Path

DRIVER = Path(__file__).with_name("uat_native_sidepanel_feasibility.py")
SPEC = importlib.util.spec_from_file_location("native_sidepanel_gate", DRIVER)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def native_receipt():
    """Return only synthetic, non-secret browser identity metadata."""
    extension = "a" * 32
    url = f"chrome-extension://{extension}/sidepanel.html#/"
    return {
        "diagnosticOnly": True,
        "nativeUatQualified": False,
        "certifiesRelease": False,
        "gesture": "settings-switch-to-sidebar",
        "extensionId": extension,
        "nativeContexts": [
            {
                "contextType": "SIDE_PANEL",
                "contextId": "context-1",
                "documentId": "00000000-0000-4000-8000-000000000001",
                "documentUrl": url,
                "windowId": 7,
            }
        ],
        "sameUrlTabContexts": 0,
        "nativePageCount": 1,
        "page": {
            "url": url,
            "windowId": 7,
            "tabPresent": False,
            "focusedAfterClick": True,
            "targetId": "target-1",
            "targetUrl": url,
        },
        "artifactSha256": "b" * 64,
        "resourceReadbacks": [
            {"path": name, "sha256": "c" * 64}
            for name in ["manifest.json", "background.js", "options.html", "sidepanel.html"]
        ],
        "artifactVerifiedAfter": True,
        "contextClosed": True,
        "pageErrors": 0,
        "phase": "complete",
    }


def browser_report():
    return {
        "errors": [],
        "config": {"workers": 1, "projects": [{"retries": 0, "repeatEach": 1, "timeout": 180_000}]},
        "stats": {"expected": 1, "unexpected": 0, "skipped": 0, "flaky": 0},
        "suites": [
            {
                "specs": [
                    {
                        "title": gate.CASE_TITLE,
                        "file": gate.CASE_FILE,
                        "tests": [
                            {
                                "expectedStatus": "passed",
                                "status": "expected",
                                "results": [{"status": "passed", "retry": 0}],
                            }
                        ],
                    }
                ]
            }
        ],
    }


class NativeAdmissionTests(unittest.TestCase):
    def test_genuine_native_metadata_is_admitted_as_diagnostic_only(self):
        gate.validate_native(native_receipt())
        gate.validate_report(browser_report())

    def test_native_identity_and_no_tab_fallback_are_mandatory(self):
        for field, value in [
            ("contextType", "TAB"),
            ("contextId", ""),
            ("documentId", "not-a-document"),
            ("windowId", 8),
            ("documentUrl", "chrome-extension://foreign/sidepanel.html"),
        ]:
            with self.subTest(field=field):
                data = native_receipt()
                data["nativeContexts"][0][field] = value
                with self.assertRaises(ValueError):
                    gate.validate_native(data)
        for contexts in [[], native_receipt()["nativeContexts"] * 2]:
            data = native_receipt()
            data["nativeContexts"] = contexts
            with self.assertRaises(ValueError):
                gate.validate_native(data)
        data = native_receipt()
        data["sameUrlTabContexts"] = 1
        with self.assertRaises(ValueError):
            gate.validate_native(data)

    def test_actual_page_action_window_and_target_must_match(self):
        for field, value in [
            ("windowId", 8),
            ("tabPresent", True),
            ("focusedAfterClick", False),
            ("targetId", ""),
            ("url", "https://example.invalid/sidepanel.html"),
            ("targetUrl", "chrome-extension://foreign/sidepanel.html"),
        ]:
            with self.subTest(field=field):
                data = native_receipt()
                data["page"][field] = value
                with self.assertRaises(ValueError):
                    gate.validate_native(data)

    def test_closure_and_truthful_scope_are_mandatory(self):
        for field, value in [
            ("diagnosticOnly", False),
            ("nativeUatQualified", True),
            ("certifiesRelease", True),
            ("gesture", "evaluate"),
            ("artifactSha256", "bad"),
            ("resourceReadbacks", []),
            ("artifactVerifiedAfter", False),
            ("contextClosed", False),
            ("pageErrors", 1),
            ("nativePageCount", 0),
        ]:
            with self.subTest(field=field):
                data = native_receipt()
                data[field] = value
                with self.assertRaises(ValueError):
                    gate.validate_native(data)
        data = native_receipt()
        data["privateBody"] = "synthetic output must not be published"
        with self.assertRaises(ValueError):
            gate.validate_native(data)

    def test_exact_single_first_attempt_report_is_required(self):
        for change in ["extra", "missing", "global", "skipped", "failed", "retry", "retries", "workers"]:
            with self.subTest(change=change):
                data = browser_report()
                spec = data["suites"][0]["specs"][0]
                if change == "extra":
                    data["suites"][0]["specs"].append(copy.deepcopy(spec))
                elif change == "missing":
                    data["suites"] = []
                elif change == "global":
                    data["errors"] = [{"message": "synthetic global failure"}]
                elif change in {"skipped", "failed"}:
                    spec["tests"][0]["results"][0]["status"] = change
                elif change == "retry":
                    spec["tests"][0]["results"][0]["retry"] = 1
                else:
                    if change == "workers":
                        data["config"][change] = 2
                    else:
                        data["config"]["projects"][0][change] = 2
                with self.assertRaises(ValueError):
                    gate.validate_report(data)

    def test_attempt_and_source_admission_are_exact(self):
        gate.validate_admission("push", gate.DIAGNOSTIC_REF, "1", gate.SOURCE_SHA, "")
        good = ["push", gate.DIAGNOSTIC_REF, "1", gate.SOURCE_SHA, ""]
        for index, value in enumerate(["workflow_dispatch", "refs/heads/foreign", "2", "d" * 40, " M app.py"]):
            args = good.copy()
            args[index] = value
            with self.assertRaises(ValueError):
                gate.validate_admission(*args)

    def test_cleanup_or_source_failure_cannot_become_success(self):
        for complete, gone, clean, failure in itertools.product([False, True], repeat=4):
            self.assertEqual(
                gate.is_complete("complete" if complete else "browser", gone, clean, failure),
                complete and gone and clean and not failure,
            )

    def test_nested_raw_fields_or_unsafe_resources_are_rejected(self):
        for target in ["native", "page", "resource"]:
            data = native_receipt()
            selected = {
                "native": data["nativeContexts"][0],
                "page": data["page"],
                "resource": data["resourceReadbacks"][0],
            }[target]
            selected["privateBody"] = "synthetic forbidden output"
            with self.assertRaises(ValueError):
                gate.validate_native(data)
        for bad_path in ["/absolute.js", "../foreign.js", "manifest.json"]:
            data = native_receipt()
            data["resourceReadbacks"].append({"path": bad_path, "sha256": "d" * 64})
            with self.assertRaises(ValueError):
                gate.validate_native(data)


if __name__ == "__main__":
    unittest.main()
