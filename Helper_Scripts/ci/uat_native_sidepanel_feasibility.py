"""One hosted native-surface diagnostic; pure validators use only the stdlib."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

SOURCE_SHA = "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"
DIAGNOSTIC_REF = "refs/heads/codex/uat390-391-controlled-qualification-20261203"
CASE_FILE = "uat_native_sidepanel_feasibility.spec.cjs"
CASE_TITLE = "opens an actual docked sidepanel through the existing Settings button"
LAUNCH_CHECKPOINTS = {
    "not-started",
    "persistent-context",
    "page-observers",
    "extension-worker",
    "extension-identity",
    "manifest-file",
    "manifest-readback",
    "manifest-match",
    "options-page",
    "ready",
}
LAUNCH_EXCEPTION_CLASSES = {"none", "Error", "TimeoutError", "TypeError", "SyntaxError", "unclassified"}
MANIFEST_OBSERVATION_FIELDS = {
    "artifactLocalized",
    "artifactDeclaresLocale",
    "runtimeLocalePresent",
    "runtimeLocaleValid",
    "remainderEqual",
}
DRIVER_PROFILE = "public-cdp-onconnect-instrumented"
DRIVER_BOOLEAN_FIELDS = {
    "runtimeBound",
    "ownerEndpointMatched",
    "targetContextMatched",
    "senderDocumentMatched",
    "documentStable",
    "listenerRetired",
    "receiverPortsRetired",
    "initiatorRetired",
    "proofHandlesRetired",
    "proofRetired",
    "secondaryRetired",
    "withinAllowance",
    "noDefaults",
}


def public_launch_observation(data: object) -> dict:
    """Project only finite launch labels; never copy private error details."""
    if not isinstance(data, dict):
        return {"availability": "invalid"}
    if "launchObservation" not in data:
        return {"availability": "missing"}
    observed = data["launchObservation"]
    if (
        not isinstance(observed, dict)
        or set(observed) != {"checkpoint", "outcome", "exceptionClass", "contextReturned"}
        or type(observed["contextReturned"]) is not bool
    ):
        return {"availability": "invalid"}
    for field, allowed in (
        ("checkpoint", LAUNCH_CHECKPOINTS),
        ("outcome", {"pending", "passed", "failed"}),
        ("exceptionClass", LAUNCH_EXCEPTION_CLASSES),
    ):
        if not isinstance(observed[field], str) or observed[field] not in allowed:
            return {"availability": "invalid"}
    return {"availability": "present", **observed}


def public_manifest_observation(data: object) -> dict:
    """Publish only exact boolean manifest facts, never keys or manifest values."""
    if not isinstance(data, dict):
        return {"availability": "invalid"}
    if "manifestObservation" not in data:
        return {"availability": "missing"}
    observed = data["manifestObservation"]
    if (
        not isinstance(observed, dict)
        or set(observed) != MANIFEST_OBSERVATION_FIELDS
        or any(type(value) is not bool for value in observed.values())
    ):
        return {"availability": "invalid"}
    return {"availability": "present", **observed}


NATIVE_CAPABILITY_TYPES = (
    "page",
    "other",
    "background_page",
    "iframe",
    "worker",
    "shared_worker",
    "service_worker",
    "webview",
    "tab",
)
NATIVE_CAPABILITY_STATUSES = {"observed", "unsupported", "invalid", "failed", "timed-out"}

TARGET_FACT_GROUPS = (
    ("contextValid", "contextMissing", "contextInvalid"),
    ("attachedTrue", "attachedFalse", "attachedUnknown"),
    ("subtypePresent", "subtypeAbsent", "subtypeInvalid"),
    ("sameContext", "differentContext", "unknownContext"),
)
PUBLIC_PAGE_COUNTS = (
    "total",
    "sidepanel",
    "options",
    "empty",
    "other",
    "pageEvents",
    "closedPages",
    "sidepanelSeenPages",
)


def _valid_target_facts(value: object, count: int) -> bool:
    """Require exact closed aggregates; ambiguous references never prove equality."""
    fields = {"optionsTargets", "optionsReference"} | {key for group in TARGET_FACT_GROUPS for key in group}
    if not isinstance(value, dict) or set(value) != fields:
        return False
    if any(type(value[key]) is not int or not 0 <= value[key] <= 8 for key in fields - {"optionsReference"}):
        return False
    reference = value["optionsReference"]
    if type(reference) is not str or reference not in {"missing", "unique", "ambiguous", "invalid"}:
        return False
    options = value["optionsTargets"]
    if (
        reference == "missing"
        and options != 0
        or reference in {"unique", "invalid"}
        and options != 1
        or reference == "ambiguous"
        and options < 2
        or any(sum(value[key] for key in group) != count for group in TARGET_FACT_GROUPS)
    ):
        return False
    compared = value["sameContext"] + value["differentContext"]
    return compared == (value["contextValid"] if reference == "unique" else 0)


def public_page_observation(data: object) -> dict:
    """Project synchronous public Page counts without URLs, IDs or Page substitutes."""
    if not isinstance(data, dict):
        return {"availability": "invalid"}
    if "publicPageObservation" not in data:
        return {"availability": "missing"}
    value = data["publicPageObservation"]
    if (
        not isinstance(value, dict)
        or set(value) != {"status", "listenerCleanup", *PUBLIC_PAGE_COUNTS}
        or type(value["status"]) is not str
        or value["status"] not in {"observed", "invalid"}
        or type(value["listenerCleanup"]) is not bool
    ):
        return {"availability": "invalid"}
    if value["status"] == "invalid":
        if any(value[key] is not None for key in PUBLIC_PAGE_COUNTS):
            return {"availability": "invalid"}
    elif (
        value["listenerCleanup"] is not True
        or any(type(value[key]) is not int or not 0 <= value[key] <= 16 for key in PUBLIC_PAGE_COUNTS)
        or value["total"] != sum(value[key] for key in ("sidepanel", "options", "empty", "other"))
        or value["sidepanelSeenPages"] < value["sidepanel"]
    ):
        return {"availability": "invalid"}
    return {"availability": "present", **value}


def public_native_capability_observation(data: object) -> dict:
    """Project optional closed facts without weakening native Page admission."""
    if not isinstance(data, dict):
        return {"availability": "invalid"}
    if "nativeCapabilityObservation" not in data:
        return {"availability": "missing"}
    value = data["nativeCapabilityObservation"]
    if not isinstance(value, dict) or set(value) != {"inputs", "cdp", "views"}:
        return {"availability": "invalid"}
    inputs, cdp, views = value["inputs"], value["cdp"], value["views"]
    if (
        not isinstance(inputs, dict)
        or set(inputs) != {"extensionIdValid", "nativeWindowIdValid"}
        or any(type(item) is not bool for item in inputs.values())
        or not isinstance(cdp, dict)
        or set(cdp) != {"status", "targetCounts", "targetFacts", "sessionDetached", "queryEntered", "rejection"}
        or not isinstance(views, dict)
        or set(views)
        != {
            "status",
            "windowCount",
            "visibility",
            "focused",
            "foregroundWindow",
            "windowQueryEntered",
            "queryEntered",
            "windowIdsEqual",
            "rejection",
        }
        or any(
            type(row["status"]) is not str or row["status"] not in NATIVE_CAPABILITY_STATUSES for row in (cdp, views)
        )
        or cdp["sessionDetached"] is not None
        and type(cdp["sessionDetached"]) is not bool
        or type(cdp["queryEntered"]) is not bool
        or type(cdp["rejection"]) is not str
        or cdp["rejection"] not in {"none", "invalid-extension-id"}
        or type(views["foregroundWindow"]) is not str
        or views["foregroundWindow"] not in {"unobserved", "valid", "invalid", "unsupported", "failed"}
        or type(views["rejection"]) is not str
        or views["rejection"]
        not in {
            "none",
            "unobserved",
            "invalid-extension-id",
            "foreground-window-unavailable",
            "invalid-foreground-window",
        }
        or any(
            views[key] is not None and type(views[key]) is not bool
            for key in (
                "windowQueryEntered",
                "queryEntered",
                "windowIdsEqual",
            )
        )
    ):
        return {"availability": "invalid"}
    if not inputs["extensionIdValid"]:
        if (
            any(row["status"] != "invalid" or row["rejection"] != "invalid-extension-id" for row in (cdp, views))
            or cdp["queryEntered"] is not False
            or views["queryEntered"] is not False
            or views["windowQueryEntered"] is not False
            or views["foregroundWindow"] != "unobserved"
        ):
            return {"availability": "invalid"}
    elif cdp["rejection"] != "none" or views["rejection"] == "invalid-extension-id":
        return {"availability": "invalid"}
    if views["foregroundWindow"] in {"valid", "failed"} and views["windowQueryEntered"] is not True:
        return {"availability": "invalid"}
    if views["foregroundWindow"] in {"unobserved", "unsupported"} and views["windowQueryEntered"] is True:
        return {"availability": "invalid"}
    if views["foregroundWindow"] == "valid" and inputs["nativeWindowIdValid"]:
        if type(views["windowIdsEqual"]) is not bool:
            return {"availability": "invalid"}
    elif views["windowIdsEqual"] is not None:
        return {"availability": "invalid"}
    if (
        views["queryEntered"] is True
        and (views["windowQueryEntered"] is not True or views["foregroundWindow"] != "valid")
        or views["rejection"] == "invalid-foreground-window"
        and (views["foregroundWindow"] != "invalid" or views["queryEntered"] is not False)
        or views["rejection"] == "foreground-window-unavailable"
        and (views["foregroundWindow"] != "unsupported" or views["queryEntered"] is not False)
    ):
        return {"availability": "invalid"}
    counts = cdp["targetCounts"]
    if cdp["status"] == "observed":
        if (
            not isinstance(counts, dict)
            or set(counts) != set(NATIVE_CAPABILITY_TYPES)
            or any(type(count) is not int or not 0 <= count <= 8 for count in counts.values())
            or sum(counts.values()) > 8
            or cdp["sessionDetached"] is not True
            or cdp["queryEntered"] is not True
            or not _valid_target_facts(cdp["targetFacts"], sum(counts.values()))
        ):
            return {"availability": "invalid"}
    elif counts is not None or cdp["targetFacts"] is not None:
        return {"availability": "invalid"}
    count = views["windowCount"]
    if views["status"] == "observed":
        if (
            type(count) is not int
            or not 0 <= count <= 8
            or views["queryEntered"] is not True
            or views["windowQueryEntered"] is not True
            or views["foregroundWindow"] != "valid"
            or views["rejection"] != "none"
        ):
            return {"availability": "invalid"}
        if count == 1:
            if views["visibility"] not in ("visible", "hidden") or type(views["focused"]) is not bool:
                return {"availability": "invalid"}
        elif views["visibility"] != "unobserved" or views["focused"] is not None:
            return {"availability": "invalid"}
    elif count is not None or views["visibility"] != "unobserved" or views["focused"] is not None:
        return {"availability": "invalid"}
    return {
        "availability": "present",
        "inputs": dict(inputs),
        "cdp": {
            **cdp,
            "targetCounts": dict(counts) if counts is not None else None,
            "targetFacts": dict(cdp["targetFacts"]) if cdp["targetFacts"] is not None else None,
        },
        "views": dict(views),
    }


def public_instrumented_driver_observation(data: object) -> dict:
    """Expose exact closed protocol facts; identifiers and errors stay private."""
    if not isinstance(data, dict):
        return {"availability": "invalid"}
    if "instrumentedDriverObservation" not in data:
        return {"availability": "missing"}
    value = data["instrumentedDriverObservation"]
    if (
        not isinstance(value, dict)
        or set(value)
        != DRIVER_BOOLEAN_FIELDS
        | {
            "profile",
            "status",
            "checkpoint",
            "reason",
            "workerContinuity",
            "workerLifecycleEffects",
            "connectAttempts",
            "originalOwnerPageCount",
        }
        or value["profile"] != DRIVER_PROFILE
        or value["workerContinuity"] != "unknown"
        or value["workerLifecycleEffects"] != "unverified"
        or type(value["status"]) is not str
        or value["status"] not in {"pending", "ready", "failed"}
        or type(value["checkpoint"]) is not str
        or value["checkpoint"] not in {"owner", "native-target", "document", "proof-retirement", "actions"}
        or type(value["reason"]) is not str
        or value["reason"] not in {"none", "operation-failed", "cleanup-failed"}
        or any(value[key] is not None and type(value[key]) is not bool for key in DRIVER_BOOLEAN_FIELDS)
        or type(value["connectAttempts"]) is not int
        or not 0 <= value["connectAttempts"] <= 1
        or value["originalOwnerPageCount"] is not None
        and (type(value["originalOwnerPageCount"]) is not int or not 0 <= value["originalOwnerPageCount"] <= 16)
    ):
        return {"availability": "invalid"}
    if value["connectAttempts"] == 0:
        if value["noDefaults"] is not None or value["secondaryRetired"] is not None:
            return {"availability": "invalid"}
    elif value["noDefaults"] is not True:
        return {"availability": "invalid"}
    for consequence, prerequisites in (
        ("ownerEndpointMatched", ("runtimeBound",)),
        ("targetContextMatched", ("ownerEndpointMatched",)),
        ("senderDocumentMatched", ("targetContextMatched",)),
        ("documentStable", ("senderDocumentMatched",)),
        ("withinAllowance", ("documentStable", "proofRetired", "proofHandlesRetired")),
    ):
        if value[consequence] is True and any(value[key] is not True for key in prerequisites):
            return {"availability": "invalid"}
    if value["status"] == "ready" and (
        value["checkpoint"] != "actions"
        or value["reason"] != "none"
        or value["connectAttempts"] != 1
        or type(value["originalOwnerPageCount"]) is not int
        or any(value[key] is not True for key in DRIVER_BOOLEAN_FIELDS)
    ):
        return {"availability": "invalid"}
    return {"availability": "present", **value}


def validate_admission(event: str, ref: str, attempt: str, head: str, dirty: str) -> None:
    """Admit only the declared first-attempt push and immutable application."""
    if (event, ref, attempt, head, dirty) != ("push", DIAGNOSTIC_REF, "1", SOURCE_SHA, ""):
        raise ValueError("Unexpected diagnostic admission")


def validate_report(report: dict) -> None:
    """Require exactly one passing first-attempt Playwright case, without skips."""
    config = report.get("config", {})
    projects = config.get("projects", [])
    if report.get("errors") != [] or config.get("workers") != 1 or len(projects) != 1:
        raise ValueError("Unexpected browser report configuration")
    if any(projects[0].get(key) != value for key, value in {"retries": 0, "repeatEach": 1, "timeout": 180_000}.items()):
        raise ValueError("Browser case budgets or retry policy changed")
    rows = []

    def visit(suite):
        rows.extend(suite.get("specs", []))
        for child in suite.get("suites", []):
            visit(child)

    for suite in report.get("suites", []):
        visit(suite)
    if len(rows) != 1 or rows[0].get("title") != CASE_TITLE or rows[0].get("file") != CASE_FILE:
        raise ValueError("Unexpected browser inventory")
    tests = rows[0].get("tests", [])
    if len(tests) != 1 or tests[0].get("expectedStatus") != "passed" or tests[0].get("status") != "expected":
        raise ValueError("Browser case was not an expected pass")
    results = tests[0].get("results", [])
    if len(results) != 1 or results[0].get("status") != "passed" or results[0].get("retry") != 0:
        raise ValueError("Browser case failed, skipped or retried")
    if any(
        report.get("stats", {}).get(key) != value
        for key, value in {"expected": 1, "unexpected": 0, "skipped": 0, "flaky": 0}.items()
    ):
        raise ValueError("Unexpected browser outcome accounting")


def validate_native(data: dict) -> None:
    """Reject tab lookalikes, foreign targets and unsupported completion claims."""
    if "instrumentedDriverObservation" in data:
        driver = public_instrumented_driver_observation(data)
        if driver.get("availability") != "present" or driver.get("status") != "ready":
            raise ValueError("Instrumented driver identity or retirement was not proved")
        data = {key: value for key, value in data.items() if key != "instrumentedDriverObservation"}
    if "publicPageObservation" in data:
        pages = public_page_observation(data)
        if pages.get("availability") != "present" or pages.get("status") != "observed":
            raise ValueError("Invalid optional public Page observation or listener cleanup")
        data = {key: value for key, value in data.items() if key != "publicPageObservation"}
    if "nativeCapabilityObservation" in data:
        if public_native_capability_observation(data)["availability"] != "present":
            raise ValueError("Invalid optional native capability observation")
        data = {key: value for key, value in data.items() if key != "nativeCapabilityObservation"}
    if set(data) != {
        "diagnosticOnly",
        "nativeUatQualified",
        "certifiesRelease",
        "gesture",
        "extensionId",
        "nativeContexts",
        "sameUrlTabContexts",
        "page",
        "artifactSha256",
        "resourceReadbacks",
        "artifactVerifiedAfter",
        "contextClosed",
        "pageErrors",
        "phase",
        "nativePageCount",
        "launchObservation",
        "manifestObservation",
    }:
        raise ValueError("Unexpected native receipt fields")
    if public_launch_observation(data) != {
        "availability": "present",
        "checkpoint": "ready",
        "outcome": "passed",
        "exceptionClass": "none",
        "contextReturned": True,
    }:
        raise ValueError("Native launch did not prove a returned context and completed setup")
    if public_manifest_observation(data) != {
        "availability": "present",
        "artifactLocalized": True,
        "artifactDeclaresLocale": False,
        "runtimeLocalePresent": True,
        "runtimeLocaleValid": True,
        "remainderEqual": True,
    }:
        raise ValueError("Runtime manifest did not preserve the exact localized artifact")
    extension = data.get("extensionId", "")
    if not re.fullmatch("[a-p]{32}", extension):
        raise ValueError("Invalid extension identity")

    def panel_url(value):
        url = urlsplit(value)
        return url.scheme == "chrome-extension" and url.netloc == extension and url.path == "/sidepanel.html"

    contexts = data.get("nativeContexts", [])
    if len(contexts) != 1 or data.get("sameUrlTabContexts") != 0:
        raise ValueError("A unique native sidepanel is required")
    native = contexts[0]
    page = data.get("page", {})
    if set(native) != {"contextType", "contextId", "documentId", "documentUrl", "windowId"} or set(page) != {
        "url",
        "windowId",
        "tabPresent",
        "focusedAfterClick",
        "targetId",
        "targetUrl",
    }:
        raise ValueError("Unexpected native identity fields")
    if native.get("contextType") != "SIDE_PANEL" or not native.get("contextId"):
        raise ValueError("The context is not an actual SIDE_PANEL")
    try:
        UUID(native.get("documentId", ""))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Missing native document identity") from None
    if type(native.get("windowId")) is not int or native["windowId"] < 0 or page.get("windowId") != native["windowId"]:
        raise ValueError("Native window identity differs")
    if not all(
        panel_url(value) for value in [native.get("documentUrl", ""), page.get("url", ""), page.get("targetUrl", "")]
    ):
        raise ValueError("Native document and observed target differ")
    if page.get("tabPresent") is not False or page.get("focusedAfterClick") is not True or not page.get("targetId"):
        raise ValueError("No actionable native page was proved")
    expected = {
        "diagnosticOnly": True,
        "nativeUatQualified": False,
        "certifiesRelease": False,
        "gesture": "settings-switch-to-sidebar",
        "artifactVerifiedAfter": True,
        "contextClosed": True,
        "pageErrors": 0,
        "phase": "complete",
        "nativePageCount": 1,
    }
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError("Incomplete closure or unsupported scope claim")
    if not re.fullmatch("[0-9a-f]{64}", data.get("artifactSha256", "")):
        raise ValueError("Missing production artifact identity")
    resources = data.get("resourceReadbacks", [])
    paths = [row.get("path", "") for row in resources]
    if not {"manifest.json", "background.js", "options.html", "sidepanel.html"}.issubset(paths) or len(paths) != len(
        set(paths)
    ):
        raise ValueError("Missing or duplicate artifact resource readback")
    for row in resources:
        if set(row) != {"path", "sha256"}:
            raise ValueError("Unexpected resource readback fields")
        path = Path(row["path"])
        if path.is_absolute() or ".." in path.parts or not re.fullmatch("[0-9a-f]{64}", row.get("sha256", "")):
            raise ValueError("Unsafe artifact resource identity")


def is_complete(phase: str, group_gone: bool, source_clean: bool, cleanup_failed: bool) -> bool:
    """A passing browser case cannot override incomplete source or cleanup proof."""
    return phase == "complete" and group_gone is True and source_clean is True and cleanup_failed is False


def main() -> None:
    """Run the reviewed hosted case, retaining only a content-free capsule."""
    capsule = {
        "schemaVersion": 1,
        "diagnosticOnly": True,
        "nativeUatQualified": False,
        "certifiesRelease": False,
        "feasibilityPassed": False,
        "sourceSha": SOURCE_SHA,
        "launchObservation": {"availability": "missing"},
        "manifestObservation": {"availability": "missing"},
        "nativeCapabilityObservation": {"availability": "missing"},
        "publicPageObservation": {"availability": "missing"},
        "instrumentedDriverObservation": {"availability": "missing"},
        "driverProfile": DRIVER_PROFILE,
    }
    output = Path(os.environ["UAT_CAPSULE_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = Path(os.environ["UAT_SOURCE_ROOT"]).resolve()
    node = shutil.which("node")
    git = shutil.which("git")
    process = None
    runtime = None
    phase = "admission"

    def source_state():
        head = subprocess.check_output([git, "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output([git, "-C", str(source), "status", "--porcelain"], text=True).strip()
        validate_admission(
            os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"], os.environ["GITHUB_RUN_ATTEMPT"], head, dirty
        )

    try:
        if (
            sys.platform != "linux"
            or sys.version_info[:2] != (3, 12)
            or not node
            or not git
            or not os.environ.get("DISPLAY")
            or os.environ.get("UAT_NATIVE_DRIVER_PROFILE") != DRIVER_PROFILE
        ):
            raise ValueError("Declared hosted Linux Python and Xvfb prerequisites are required")
        source_state()
        capsule["sourceCleanBefore"] = True
        diagnostic = Path(__file__).resolve().parents[2]
        diagnostic_head = subprocess.check_output([git, "-C", str(diagnostic), "rev-parse", "HEAD"], text=True).strip()
        if diagnostic_head != os.environ["GITHUB_SHA"] or not re.fullmatch("[0-9a-f]{40}", diagnostic_head):
            raise ValueError("Diagnostic revision differs from the admitted event")
        capsule["diagnosticSha"] = diagnostic_head
        runtime = Path(tempfile.mkdtemp(prefix="native-sidepanel-", dir=os.environ["RUNNER_TEMP"]))
        profile = runtime / "profile"
        profile.mkdir(mode=0o700)
        frontend = source / "apps/tldw-frontend"
        report = runtime / "playwright.json"
        receipt = runtime / "native.json"
        config = runtime / "playwright.config.cjs"
        config.write_text(
            "const {createRequire}=require('node:module');\n"
            f"const {{defineConfig}}=createRequire({json.dumps(str(frontend / 'package.json'))})('@playwright/test');\n"
            f"module.exports=defineConfig({json.dumps({'testDir': str(Path(__file__).parent), 'testMatch': CASE_FILE, 'forbidOnly': True, 'workers': 1, 'retries': 0, 'repeatEach': 1, 'timeout': 180000, 'projects': [{'name': 'native-chromium'}], 'reporter': [['json', {'outputFile': str(report)}]], 'outputDir': str(runtime / 'browser-output')})});\n",
            encoding="utf-8",
        )
        # Preserve Xvfb and browser prerequisites; never inherit provider/auth credentials.
        child = {
            key: os.environ[key]
            for key in (
                "PATH",
                "DISPLAY",
                "XAUTHORITY",
                "LANG",
                "LC_ALL",
                "LD_LIBRARY_PATH",
                "PLAYWRIGHT_BROWSERS_PATH",
            )
            if key in os.environ
        }
        child.update(
            HOME=str(runtime),
            CI="true",
            UAT_SOURCE_ROOT=str(source),
            UAT_NATIVE_RECEIPT=str(receipt),
            UAT_NATIVE_PROFILE=str(profile),
            UAT_NATIVE_DRIVER_PROFILE=DRIVER_PROFILE,
        )
        phase = "browser"
        with (runtime / "browser.private.log").open("wb") as stream:
            process = subprocess.Popen(
                [node, str(frontend / "node_modules/@playwright/test/cli.js"), "test", "--config", str(config)],
                cwd=frontend,
                env=child,
                stdout=stream,
                stderr=stream,
                start_new_session=True,
                umask=0o077,
            )
            exitcode = process.wait(timeout=240)
            capsule["browserExit"] = exitcode
            if receipt.is_file():
                capsule["launchObservation"] = {"availability": "invalid"}
                capsule["manifestObservation"] = {"availability": "invalid"}
                capsule["nativeCapabilityObservation"] = {"availability": "invalid"}
                capsule["publicPageObservation"] = {"availability": "invalid"}
                capsule["instrumentedDriverObservation"] = {"availability": "invalid"}
                raw = json.loads(receipt.read_text(encoding="utf-8"))
                capsule["launchObservation"] = public_launch_observation(raw)
                capsule["manifestObservation"] = public_manifest_observation(raw)
                capsule["nativeCapabilityObservation"] = public_native_capability_observation(raw)
                capsule["publicPageObservation"] = public_page_observation(raw)
                capsule["instrumentedDriverObservation"] = public_instrumented_driver_observation(raw)
                if not isinstance(raw, dict):
                    raise ValueError("Invalid native receipt")
                stages = {
                    "extension-launch",
                    "settings-ui",
                    "user-click",
                    "native-context",
                    "native-page",
                    "resource-readback",
                    "complete",
                }
                capsule["nativeProgress"] = {
                    "phase": raw.get("phase") if raw.get("phase") in stages else "invalid",
                    "sidePanelContexts": len(raw.get("nativeContexts", [])),
                    "nativePageCount": raw.get("nativePageCount") if type(raw.get("nativePageCount")) is int else None,
                    "contextClosed": raw.get("contextClosed") is True,
                    "artifactVerifiedAfter": raw.get("artifactVerifiedAfter") is True,
                }
            if exitcode != 0:
                raise ValueError("Native feasibility browser case failed")
        phase = "report"
        validate_report(json.loads(report.read_text(encoding="utf-8")))
        native = json.loads(receipt.read_text(encoding="utf-8"))
        if "instrumentedDriverObservation" not in native:
            raise ValueError("The declared instrumented driver receipt is required")
        validate_native(native)
        capsule.update(native=native, browserReportSha256=hashlib.sha256(report.read_bytes()).hexdigest())
        phase = "complete"
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        capsule.update(failurePhase=phase, failureType=type(error).__name__)
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                capsule["cleanupFailure"] = True
        group_gone = process is None
        if process is not None:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    group_gone = True
                    break
                time.sleep(0.05)
        capsule["ownedGroupGone"] = group_gone
        try:
            source_state()
            capsule["sourceCleanAfter"] = True
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            capsule["sourceCleanAfter"] = False
        if runtime is not None and group_gone:
            try:
                shutil.rmtree(runtime)
            except OSError:
                capsule["cleanupFailure"] = True
        capsule["feasibilityPassed"] = is_complete(
            phase, group_gone, capsule["sourceCleanAfter"], capsule.get("cleanupFailure", False)
        )
        (output / "native-sidepanel-feasibility.json").write_text(
            json.dumps(capsule, indent=2) + "\n", encoding="utf-8"
        )
    if not capsule["feasibilityPassed"]:
        raise SystemExit("Native surface diagnostic failed; private browser output is not published")


if __name__ == "__main__":
    main()
