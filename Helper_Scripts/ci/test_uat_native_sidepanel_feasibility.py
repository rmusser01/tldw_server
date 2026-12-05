"""Pure admission controls; no browser, app, dependency or service is started."""

import copy
import importlib.util
import itertools
import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

DRIVER = Path(__file__).with_name("uat_native_sidepanel_feasibility.py")
SPEC = importlib.util.spec_from_file_location("native_sidepanel_gate", DRIVER)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def launch_observation():
    """Return synthetic completed setup metadata, never a native-run claim."""
    return {"checkpoint": "ready", "outcome": "passed", "exceptionClass": "none", "contextReturned": True}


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
        "launchObservation": launch_observation(),
        "manifestObservation": manifest_observation(),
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


class NativeLaunchObservationTests(unittest.TestCase):
    def test_completed_launch_observation_preserves_native_admission(self):
        data = native_receipt()
        gate.validate_native(data)
        self.assertEqual(gate.public_launch_observation(data), {"availability": "present", **launch_observation()})

    def test_native_completion_requires_a_launch_observation(self):
        data = native_receipt()
        del data["launchObservation"]
        with self.assertRaises(ValueError):
            gate.validate_native(data)

    def test_missing_and_malformed_observations_have_closed_dispositions(self):
        self.assertEqual(gate.public_launch_observation({}), {"availability": "missing"})
        for value in [None, False, [], "private-value", {}, {"checkpoint": "ready"}]:
            with self.subTest(value=value):
                self.assertEqual(
                    gate.public_launch_observation({"launchObservation": value}), {"availability": "invalid"}
                )
        for receipt in [None, False, [], "private-value"]:
            with self.subTest(receipt=receipt):
                self.assertEqual(gate.public_launch_observation(receipt), {"availability": "invalid"})

    def test_unknown_private_fields_and_invalid_types_are_never_copied(self):
        private = "synthetic-private-message-stack-path-and-arguments"
        for field, value in [
            ("checkpoint", private),
            ("outcome", private),
            ("exceptionClass", private),
            ("exceptionClass", private * 1024),
            ("contextReturned", private),
            ("contextReturned", 1),
            ("contextReturned", None),
            ("checkpoint", []),
            ("outcome", {}),
            ("exceptionClass", []),
            ("privateBody", private),
        ]:
            with self.subTest(field=field):
                data = native_receipt()
                data["launchObservation"][field] = value
                observed = gate.public_launch_observation(data)
                self.assertEqual(observed, {"availability": "invalid"})
                self.assertNotIn(private, json.dumps(observed))
                with self.assertRaises(ValueError):
                    gate.validate_native(data)

    def test_failed_checkpoints_remain_closed_observations_and_cannot_qualify(self):
        for checkpoint in [
            "not-started",
            "persistent-context",
            "page-observers",
            "extension-worker",
            "extension-identity",
            "manifest-file",
            "manifest-readback",
            "manifest-match",
            "options-page",
        ]:
            for exception in ["Error", "TimeoutError", "TypeError", "SyntaxError", "unclassified"]:
                with self.subTest(checkpoint=checkpoint, exception=exception):
                    observed = {
                        "checkpoint": checkpoint,
                        "outcome": "failed",
                        "exceptionClass": exception,
                        "contextReturned": checkpoint not in {"not-started", "persistent-context"},
                    }
                    data = native_receipt()
                    data["launchObservation"] = observed
                    self.assertEqual(gate.public_launch_observation(data), {"availability": "present", **observed})
                    with self.assertRaises(ValueError):
                        gate.validate_native(data)

    def test_native_completion_requires_every_success_observation(self):
        for field, value in [
            ("checkpoint", "options-page"),
            ("outcome", "pending"),
            ("outcome", "failed"),
            ("exceptionClass", "Error"),
            ("exceptionClass", "unclassified"),
            ("contextReturned", False),
        ]:
            with self.subTest(field=field, value=value):
                data = native_receipt()
                data["launchObservation"][field] = value
                with self.assertRaises(ValueError):
                    gate.validate_native(data)

    def test_actual_spec_records_operation_boundaries_and_rethrows_without_private_output(self):
        source = DRIVER.with_suffix(".spec.cjs").read_text(encoding="utf-8")
        operations = [
            "checkpoint = 'persistent-context'",
            "context = await chromium.launchPersistentContext(",
            "contextReturned = true",
            "checkpoint = 'page-observers'",
            "context.pages().forEach(observeErrors)",
            "checkpoint = 'extension-worker'",
            "const worker = context.serviceWorkers()",
            "checkpoint = 'extension-identity'",
            "const extensionId = new URL(worker.url()).host",
            "checkpoint = 'manifest-file'",
            "const manifest = JSON.parse(",
            "checkpoint = 'manifest-readback'",
            "const observedManifest = await worker.evaluate(",
            "checkpoint = 'manifest-match'",
            "expect(observedManifest).toEqual(manifest)",
            "checkpoint = 'options-page'",
            "const options = await context.newPage()",
            "checkpoint = 'ready'",
            "receipt.launchObservation.outcome = 'passed'",
            "receipt.phase = 'settings-ui'",
        ]
        positions = [source.index(operation) for operation in operations]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(source.count("contextReturned = true"), 1)
        self.assertIn("if (receipt.launchObservation.outcome !== 'passed')", source)
        self.assertIn("receipt.launchObservation.exceptionClass = closedLaunchExceptionClass(error)", source)
        self.assertIn("throw error\n  } finally {", source)
        self.assertNotRegex(source, r"\.(?:message|stack)\b")

    def test_wrapper_projects_before_nonzero_refusal_and_keeps_original_runtime_contract(self):
        source = DRIVER.read_text(encoding="utf-8")
        self.assertLess(
            source.index('capsule["launchObservation"] = public_launch_observation(raw)'),
            source.index("if exitcode != 0:"),
        )
        self.assertIn('"launchObservation": {"availability": "missing"}', source)
        self.assertIn('capsule["launchObservation"] = {"availability": "invalid"}', source)
        self.assertIn("exitcode = process.wait(timeout=240)", source)
        spec = DRIVER.with_suffix(".spec.cjs").read_text(encoding="utf-8")
        self.assertEqual(spec.count("chromium.launchPersistentContext("), 1)
        self.assertIn("channel: 'chromium', headless: false, viewport: null", spec)
        self.assertIn("ignoreDefaultArgs: ['--disable-extensions']", spec)
        self.assertIn("test.setTimeout(180_000)", spec)
        self.assertNotIn("context.addInitScript(", spec)
        self.assertNotIn("chrome.storage.", spec)
        self.assertNotIn("sidePanel.open(", spec)


def manifest_observation():
    """Expected closed evidence for this localized, otherwise exact artifact."""
    return {
        "artifactLocalized": True,
        "artifactDeclaresLocale": False,
        "runtimeLocalePresent": True,
        "runtimeLocaleValid": True,
        "remainderEqual": True,
    }


def artifact_manifest():
    """A complete synthetic identity for the real manifest comparison boundary."""
    return {
        "manifest_version": 3,
        "name": "Owned synthetic extension",
        "version": "1.0.0",
        "default_locale": "en",
        "permissions": ["sidePanel", "storage"],
        "background": {"service_worker": "background.js"},
        "side_panel": {"default_path": "sidepanel.html"},
        "options_ui": {"page": "options.html", "open_in_tab": True},
    }


def run_actual_manifest_comparison(manifest, observed):
    """Execute only the checked-in pure helper/comparison, never the spec imports."""
    source = DRIVER.with_suffix(".spec.cjs").read_text(encoding="utf-8")
    start = source.find("function prepareManifestComparison(")
    helper = source[start : source.index("\nfunction closedLaunchExceptionClass(", start)] if start >= 0 else ""
    comparison = source[
        source.index("    receipt.launchObservation.checkpoint = 'manifest-match'") : source.index(
            "    receipt.launchObservation.checkpoint = 'options-page'"
        )
    ]
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("The existing Node executable is required for pure comparison controls")
    script = r"""
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const { isDeepStrictEqual } = require('node:util')
const vm = require('node:vm')
const input = JSON.parse(readFileSync(0, 'utf8'))
const receipt = { launchObservation: {} }
const context = {
  manifest: input.manifest, observedManifest: input.observed,
  receipt, isDeepStrictEqual,
  expect: actual => ({ toEqual: expected => assert.deepStrictEqual(actual, expected) }),
}
let accepted = false
let exceptionClass = 'none'
try {
  vm.runInNewContext(input.helper + '\n' + input.comparison, context, { timeout: 1000 })
  accepted = true
} catch (error) {
  exceptionClass = ['AssertionError', 'Error', 'TypeError'].includes(error.name) ? error.name : 'unclassified'
}
process.stdout.write(JSON.stringify({ accepted, exceptionClass, observation: receipt.manifestObservation ?? null }))
"""
    result = subprocess.run(
        [node, "--input-type=commonjs", "--eval", script],
        input=json.dumps({"helper": helper, "comparison": comparison, "manifest": manifest, "observed": observed}),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
        env={key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR") if key in os.environ},
    )
    return json.loads(result.stdout)


class NativeManifestComparisonTests(unittest.TestCase):
    def test_actual_comparator_accepts_only_the_runtime_added_locale(self):
        manifest = artifact_manifest()
        runtime = copy.deepcopy(manifest)
        runtime["current_locale"] = "en_US"
        result = run_actual_manifest_comparison(manifest, runtime)
        self.assertIs(result["accepted"], True)
        self.assertEqual(result["observation"], manifest_observation())

    def test_every_other_manifest_identity_field_still_compares_exactly(self):
        for change in ("version", "permissions", "background", "sidepanel", "unknown", "missing", "order"):
            with self.subTest(change=change):
                manifest = artifact_manifest()
                runtime = copy.deepcopy(manifest)
                runtime["current_locale"] = "en_US"
                if change == "version":
                    runtime["version"] = "2.0.0"
                elif change == "permissions":
                    runtime["permissions"].append("tabs")
                elif change == "background":
                    runtime["background"]["service_worker"] = "foreign.js"
                elif change == "sidepanel":
                    runtime["side_panel"]["default_path"] = "foreign.html"
                elif change == "unknown":
                    runtime["unexpected"] = True
                elif change == "missing":
                    del runtime["options_ui"]
                else:
                    runtime["permissions"].reverse()
                result = run_actual_manifest_comparison(manifest, runtime)
                self.assertIs(result["accepted"], False)
                self.assertIs(result["observation"]["remainderEqual"], False)

    def test_missing_or_malformed_runtime_locale_is_refused_without_copying_it(self):
        private = "synthetic-private-locale-value"
        for value in (None, False, 1, "", "x" * 33, "en_US\n", "en__US", private, [], {"private": private}):
            with self.subTest(value=value):
                manifest = artifact_manifest()
                runtime = copy.deepcopy(manifest)
                runtime["current_locale"] = value
                result = run_actual_manifest_comparison(manifest, runtime)
                self.assertIs(result["accepted"], False)
                self.assertIs(result["observation"]["runtimeLocaleValid"], False)
                self.assertNotIn(private, json.dumps(result))
        result = run_actual_manifest_comparison(artifact_manifest(), artifact_manifest())
        self.assertIs(result["accepted"], False)
        self.assertIs(result["observation"]["runtimeLocalePresent"], False)

    def test_unlocalized_or_artifact_declared_locale_is_not_adapted(self):
        for change in ("unlocalized", "declared"):
            with self.subTest(change=change):
                manifest = artifact_manifest()
                if change == "unlocalized":
                    del manifest["default_locale"]
                else:
                    manifest["current_locale"] = "en_US"
                runtime = copy.deepcopy(manifest)
                runtime["current_locale"] = "en_US"
                self.assertIs(run_actual_manifest_comparison(manifest, runtime)["accepted"], False)

    def test_successful_manifest_observation_preserves_all_native_admission(self):
        data = native_receipt()
        data["manifestObservation"] = manifest_observation()
        gate.validate_native(data)

    def test_missing_manifest_observation_cannot_qualify(self):
        data = native_receipt()
        data.pop("manifestObservation", None)
        with self.assertRaises(ValueError):
            gate.validate_native(data)

    def test_every_manifest_guard_must_be_present_true_or_false_as_required(self):
        for field, expected in manifest_observation().items():
            for value in (not expected, 1, None, "private-sentinel", [], {}):
                with self.subTest(field=field, value=value):
                    data = native_receipt()
                    data["manifestObservation"] = manifest_observation()
                    data["manifestObservation"][field] = value
                    with self.assertRaises(ValueError):
                        gate.validate_native(data)
            data = native_receipt()
            data["manifestObservation"] = manifest_observation()
            del data["manifestObservation"][field]
            with self.assertRaises(ValueError):
                gate.validate_native(data)

    def test_manifest_projection_is_closed_for_missing_malformed_or_private_fields(self):
        self.assertEqual(gate.public_manifest_observation({}), {"availability": "missing"})
        for value in (None, False, [], "private-sentinel", {}, manifest_observation() | {"private": "sentinel"}):
            with self.subTest(value=value):
                self.assertEqual(
                    gate.public_manifest_observation({"manifestObservation": value}), {"availability": "invalid"}
                )
        expected = {"availability": "present", **manifest_observation()}
        self.assertEqual(gate.public_manifest_observation({"manifestObservation": manifest_observation()}), expected)
        for field in manifest_observation():
            data = {"manifestObservation": manifest_observation()}
            data["manifestObservation"][field] = "private-sentinel"
            projected = gate.public_manifest_observation(data)
            self.assertEqual(projected, {"availability": "invalid"})
            self.assertNotIn("private-sentinel", json.dumps(projected))


def capability_observation():
    """Synthetic public-API facts; never an actionable Page substitute."""
    return {
        "inputs": {"extensionIdValid": True, "nativeWindowIdValid": True},
        "cdp": {
            "status": "observed",
            "targetCounts": {
                name: (1 if name == "other" else 0)
                for name in (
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
            },
            "sessionDetached": True,
            "queryEntered": True,
            "rejection": "none",
            "targetFacts": target_facts("missing"),
        },
        "views": {
            "status": "observed",
            "windowCount": 1,
            "visibility": "visible",
            "focused": False,
            "foregroundWindow": "valid",
            "windowQueryEntered": True,
            "queryEntered": True,
            "windowIdsEqual": True,
            "rejection": "none",
        },
    }


def run_actual_native_page_failure(scenario="owned"):
    """Run the actual failed-poll boundary and helpers against inert public seams."""
    source = DRIVER.with_suffix(".spec.cjs").read_text(encoding="utf-8")
    start = source.find("const NATIVE_CAPABILITY_TYPES")
    helpers = source[start : source.index("\ntest(title,", start)] if start >= 0 else ""
    boundary = source[source.index("    // A real panel must be exposed") : source.index("    const panel = ")]
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("The existing Node executable is required for pure capability controls")
    script = r"""
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const vm = require('node:vm')
const input = JSON.parse(readFileSync(0, 'utf8'))
const mode = input.scenario
const extensionId = 'a'.repeat(32)
const owned = `chrome-extension://${extensionId}/sidepanel.html#/`
const privateValue = 'PRIVATE-url-title-id-content-exception'
const originalError = Object.freeze(Object.defineProperty({}, 'message', {
  get() { throw new Error('Original error text was inspected') },
}))
const events = [], timers = []
let now = 0, resolveSession, resolveQuery, resolveWindow
const target = { type: 'other', url: owned, targetId: privateValue, title: privateValue }
const foreign = { type: privateValue, url: 'chrome-extension://' + 'b'.repeat(32) + '/sidepanel.html', title: privateValue }
let targets = [foreign, target]
if (mode.startsWith('target-facts-')) {
  Object.assign(target, { browserContextId: privateValue, attached: true, subtype: 'prerender' })
  const reference = { type: 'page', url: `chrome-extension://${extensionId}/options.html#/settings`, browserContextId: privateValue }
  targets.push(reference)
  if (mode === 'target-facts-missing-options') targets.pop()
  if (mode === 'target-facts-ambiguous-options') targets.push({ ...reference })
  if (mode === 'target-facts-invalid-reference') reference.browserContextId = ''
  if (mode === 'target-facts-nonpage-reference') reference.type = 'iframe'
  if (mode === 'target-facts-missing-context') delete target.browserContextId
  if (mode === 'target-facts-invalid-context') target.browserContextId = false
  if (mode === 'target-facts-different-context') target.browserContextId += '-different'
  if (mode === 'target-facts-unknown-attached') target.attached = 1
  if (mode === 'target-facts-detached') target.attached = false
  if (mode === 'target-facts-invalid-subtype') target.subtype = { privateValue }
  if (mode === 'target-facts-absent-subtype') delete target.subtype
  if (mode === 'target-facts-options-capacity') targets.push(...Array(8).fill(reference))
  if (mode === 'target-facts-options-first') targets.reverse()
  if (mode === 'target-facts-throwing-context') Object.defineProperty(target, 'browserContextId', {
    get() { throw new Error(privateValue) },
  })
  if (mode === 'target-facts-foreign-getters') for (const key of ['browserContextId', 'attached', 'subtype']) {
    Object.defineProperty(foreign, key, { get() { throw new Error(privateValue) } })
  }
}
if (mode === 'foreign') targets = [foreign, { ...target, url: owned.replace('/sidepanel.html', '/sidepanel.htmlx') }]
if (mode === 'unknown-type') targets = [{ ...target, type: privateValue }]
if (mode === 'target-shape') targets = [null]
if (mode === 'target-capacity') targets = Array(129).fill(foreign)
const session = {
  send(method, ...args) {
    events.push('query')
    assert.equal(method, 'Target.getTargets')
    assert.deepEqual(args, [])
    if (mode === 'query-throw') throw new Error(privateValue)
    if (mode === 'query-timeout') return new Promise(resolve => { resolveQuery = resolve })
    return Promise.resolve({ targetInfos: targets })
  },
  detach() {
    events.push('detach')
    if (mode === 'detach-throw') throw new Error(privateValue)
    return Promise.resolve()
  },
}
const browser = { newBrowserCDPSession() {
  if (timers.length === 0) events.push('unbounded-start')
  events.push('session')
  if (mode === 'late-session') return new Promise(resolve => { resolveSession = resolve })
  return Promise.resolve(session)
} }
const foregroundId = mode === 'foreground-window-8' ? 8 : 7
const chrome = { windows: { async getCurrent() {
  events.push('window')
  if (mode === 'window-throw') throw new Error(privateValue)
  if (mode === 'late-window') return new Promise(resolve => { resolveWindow = resolve })
  const result = { id: mode === 'invalid-foreground-window' ? -1 : foregroundId }
  Object.defineProperty(result, 'title', { get() { throw new Error('Window title read') } })
  return result
} }, extension: { getViews(scope) {
  events.push('views')
  assert.equal(scope.windowId, foregroundId)
  assert.deepEqual(Object.keys(scope), ['windowId'])
  if (mode === 'view-throw') throw new Error(privateValue)
  if (mode === 'view-shape') return false
  const view = { location: { href: owned }, document: { visibilityState: 'visible', hasFocus: () => false } }
  Object.defineProperty(view.document, 'textContent', { get() { throw new Error('Document content read') } })
  if (mode === 'view-capacity') return Array(129).fill(view)
  if (mode === 'foreign') return [{ ...view, location: { href: foreign.url } }]
  return [view]
} } }
if (mode === 'getViews-missing') delete chrome.extension.getViews
if (mode === 'window-api-missing') delete chrome.windows.getCurrent
const originalViews = chrome.extension.getViews
const originalWindow = chrome.windows.getCurrent
const originalSessionFactory = browser.newBrowserCDPSession
const context = {
  pages: () => mode === 'page-pass' ? [{ url: () => owned }] : [],
  browser: () => mode === 'no-browser' ? null : browser,
}
const options = { evaluate: (fn, scope) => {
  if (timers.length === 0) events.push('unbounded-start')
  if (fn.name === 'readForegroundOptionsWindow' && mode === 'window-rpc-throw') throw new Error(privateValue)
  if (fn.name === 'readForegroundOptionsWindow' && mode === 'window-reply-private') return Promise.resolve({ status: 'valid', queryEntered: true, windowId: privateValue })
  if (fn.name === 'readOwnedExtensionViews' && mode === 'views-rpc-throw') throw new Error(privateValue)
  return Promise.resolve(fn(scope))
} }
if (mode === 'options-api-missing') delete options.evaluate
const receipt = { nativePageCount: 0, phase: 'native-page', nativeContexts: [{ windowId: 7 }] }
if (mode === 'invalid-native-window') receipt.nativeContexts[0].windowId = -1
if (mode === 'object-native-window') receipt.nativeContexts[0].windowId = { toString() { throw new Error(privateValue) } }
if (mode === 'string-native-window') receipt.nativeContexts[0].windowId = '7'
if (mode === 'large-native-window') receipt.nativeContexts[0].windowId = 2147483648
if (mode === 'missing-native-context') delete receipt.nativeContexts
if (mode === 'receipt-fault') Object.defineProperty(receipt, 'nativeCapabilityObservation', { set() { throw new Error(privateValue) } })
const sandbox = {
  URL, chrome, context, nativeDriverContext: context, options, receipt, extensionId, originalError,
  nativeCapabilityDeadline: mode === 'expired' ? -1 : mode === 'short-window' ? 25 : 180000,
  performance: { now: () => now },
  setTimeout(fn, delay) { timers.push({ fn, delay, cleared: false }); return timers.length },
  clearTimeout(id) { timers[id - 1].cleared = true },
  isPanel(value) { const url = new URL(value); return url.hostname === extensionId && url.pathname === '/sidepanel.html' },
  expect: { poll(callback, settings) {
    assert.equal(settings.timeout, 15000)
    callback()
    return { async toBe(value) { assert.equal(value, 1); if (mode !== 'page-pass') throw originalError } }
  } },
}
if (mode === 'invalid-scope') sandbox.extensionId = { toString() { throw new Error(privateValue) } }
const replacement = mode === 'observer-fault' ? '\nobserveNativeCapabilities = async () => { throw originalError }\n' : ''
let caught = false, sameOriginalError = false
const work = vm.runInNewContext(input.helpers + replacement + '\n(async () => {\n' + input.boundary + '\n})()', sandbox, { timeout: 1000 })
const finish = Promise.resolve(work).then(() => {}, error => { caught = true; sameOriginalError = error === originalError })
;(async () => {
  if (mode === 'late-session' || mode === 'query-timeout' || mode === 'late-window') {
    for (let i = 0; i < 20; i += 1) await Promise.resolve()
    assert.equal(timers.length, 1)
    now = 1000
    timers[0].fn()
    await finish
    if (resolveSession) resolveSession(session)
    if (resolveQuery) resolveQuery({ targetInfos: targets })
    if (resolveWindow) resolveWindow({ id: foregroundId })
    for (let i = 0; i < 20; i += 1) await Promise.resolve()
  } else await finish
  process.stdout.write(JSON.stringify({ caught, sameOriginalError, observation: receipt.nativeCapabilityObservation ?? null,
    phase: receipt.phase, nativePageCount: receipt.nativePageCount, events,
    timers: timers.map(row => ({ delay: row.delay, cleared: row.cleared })),
    seamsUnchanged: browser.newBrowserCDPSession === originalSessionFactory && chrome.extension.getViews === originalViews && chrome.windows.getCurrent === originalWindow }))
})().catch(() => { process.exitCode = 1 })
"""
    result = subprocess.run(
        [node, "--input-type=commonjs", "--eval", script],
        input=json.dumps({"helpers": helpers, "boundary": boundary, "scenario": scenario}),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
        env={key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR") if key in os.environ},
    )
    return json.loads(result.stdout)


class NativeInputScopeTests(unittest.TestCase):
    def test_invalid_native_window_cannot_suppress_extension_scoped_cdp(self):
        result = run_actual_native_page_failure("invalid-native-window")
        self.assertEqual(result["observation"]["cdp"]["status"], "observed")
        self.assertIs(result["observation"]["inputs"]["nativeWindowIdValid"], False)
        self.assertIsNone(result["observation"]["views"]["windowIdsEqual"])
        self.assertIs(result["sameOriginalError"], True)
        self.assertEqual(result["nativePageCount"], 0)

    def test_foreground_window_is_derived_before_view_filtering(self):
        result = run_actual_native_page_failure("foreground-window-8")
        self.assertEqual(result["observation"]["views"]["status"], "observed")
        self.assertIs(result["observation"]["views"]["windowIdsEqual"], False)
        self.assertLess(result["events"].index("window"), result["events"].index("views"))
        self.assertIs(result["sameOriginalError"], True)
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_projector_accepts_only_the_new_closed_input_scope_receipt(self):
        value = capability_observation()
        self.assertEqual(
            gate.public_native_capability_observation({"nativeCapabilityObservation": value}),
            {"availability": "present", **value},
        )

    def test_native_metadata_is_not_coerced_or_used_as_the_foreground_filter(self):
        for scenario in (
            "invalid-native-window",
            "object-native-window",
            "string-native-window",
            "large-native-window",
            "missing-native-context",
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure(scenario)
                observed = result["observation"]
                self.assertEqual(observed["inputs"], {"extensionIdValid": True, "nativeWindowIdValid": False})
                self.assertEqual(observed["cdp"]["status"], "observed")
                self.assertEqual(observed["views"]["status"], "observed")
                self.assertIsNone(observed["views"]["windowIdsEqual"])
                self.assertIs(result["sameOriginalError"], True)
                self.assertNotIn("PRIVATE", json.dumps(result))

    def test_foreground_input_failures_leave_cdp_independent_and_views_unqueried(self):
        for scenario, status, validity, entered, rejection in (
            ("window-api-missing", "unsupported", "unsupported", False, "foreground-window-unavailable"),
            ("options-api-missing", "unsupported", "unsupported", False, "foreground-window-unavailable"),
            ("invalid-foreground-window", "invalid", "invalid", True, "invalid-foreground-window"),
            ("window-throw", "failed", "failed", True, "none"),
            ("window-rpc-throw", "failed", "unobserved", None, "unobserved"),
            ("window-reply-private", "invalid", "invalid", None, "invalid-foreground-window"),
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure(scenario)
                observed = result["observation"]
                self.assertEqual(observed["cdp"]["status"], "observed")
                self.assertEqual(observed["views"]["status"], status)
                self.assertEqual(observed["views"]["foregroundWindow"], validity)
                self.assertIs(observed["views"]["windowQueryEntered"], entered)
                self.assertEqual(observed["views"]["rejection"], rejection)
                self.assertNotIn("views", result["events"])
                self.assertIs(result["sameOriginalError"], True)
                self.assertEqual(
                    gate.public_native_capability_observation({"nativeCapabilityObservation": observed})[
                        "availability"
                    ],
                    "present",
                )
                self.assertNotIn("PRIVATE", json.dumps(result))

    def test_late_foreground_reply_cannot_start_views_or_mutate_timed_out_facts(self):
        result = run_actual_native_page_failure("late-window")
        views = result["observation"]["views"]
        self.assertEqual(views["status"], "timed-out")
        self.assertIsNone(views["windowQueryEntered"])
        self.assertIsNone(views["queryEntered"])
        self.assertIsNone(views["windowIdsEqual"])
        self.assertNotIn("views", result["events"])
        self.assertEqual(result["timers"], [{"delay": 1000, "cleared": True}])
        self.assertIs(result["sameOriginalError"], True)

    def test_entered_query_and_unknown_rpc_progress_are_distinct_closed_facts(self):
        for scenario, branch, field, expected in (
            ("query-throw", "cdp", "queryEntered", True),
            ("view-throw", "views", "queryEntered", True),
            ("getViews-missing", "views", "queryEntered", False),
            ("views-rpc-throw", "views", "queryEntered", None),
            ("window-rpc-throw", "views", "windowQueryEntered", None),
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure(scenario)
                self.assertIs(result["observation"][branch][field], expected)
                self.assertIs(result["sameOriginalError"], True)
                self.assertEqual(
                    gate.public_native_capability_observation({"nativeCapabilityObservation": result["observation"]})[
                        "availability"
                    ],
                    "present",
                )

    def test_new_input_labels_are_strict_closed_and_do_not_copy_private_fields(self):
        for branch, field, value in (
            ("inputs", "extensionIdValid", 1),
            ("inputs", "nativeWindowIdValid", "PRIVATE"),
            ("cdp", "queryEntered", 1),
            ("cdp", "rejection", []),
            ("views", "foregroundWindow", {}),
            ("views", "rejection", []),
            ("views", "windowQueryEntered", 1),
            ("views", "queryEntered", "PRIVATE"),
            ("views", "windowIdsEqual", 1),
            ("views", "windowId", "PRIVATE"),
        ):
            with self.subTest(branch=branch, field=field):
                observed = capability_observation()
                observed[branch][field] = value
                self.assertEqual(
                    gate.public_native_capability_observation({"nativeCapabilityObservation": observed}),
                    {"availability": "invalid"},
                )

    def test_contradictory_input_query_and_equality_claims_cannot_qualify(self):
        for branch, field, value in (
            ("inputs", "extensionIdValid", False),
            ("inputs", "nativeWindowIdValid", False),
            ("cdp", "queryEntered", False),
            ("views", "queryEntered", False),
            ("views", "windowQueryEntered", False),
            ("views", "windowIdsEqual", None),
            ("views", "foregroundWindow", "invalid"),
        ):
            with self.subTest(branch=branch, field=field):
                observed = capability_observation()
                observed[branch][field] = value
                self.assertEqual(
                    gate.public_native_capability_observation({"nativeCapabilityObservation": observed}),
                    {"availability": "invalid"},
                )

    def test_foreground_view_success_still_cannot_replace_original_page_identity(self):
        observed = run_actual_native_page_failure("foreground-window-8")["observation"]
        data = native_receipt()
        data["nativeCapabilityObservation"] = observed
        data["nativePageCount"] = 0
        with self.assertRaises(ValueError):
            gate.validate_native(data)

    def test_foreground_validity_cannot_claim_an_unentered_window_query(self):
        observed = capability_observation()
        observed["views"].update(
            status="failed",
            windowCount=None,
            visibility="unobserved",
            focused=None,
            queryEntered=None,
            windowQueryEntered=False,
            rejection="unobserved",
        )
        self.assertEqual(
            gate.public_native_capability_observation({"nativeCapabilityObservation": observed}),
            {"availability": "invalid"},
        )


class NativeCapabilityObservationTests(unittest.TestCase):
    def test_actual_failed_poll_records_closed_facts_and_rethrows_the_same_error(self):
        result = run_actual_native_page_failure()
        self.assertIs(result["sameOriginalError"], True)
        self.assertEqual(result["observation"], capability_observation())
        self.assertEqual(result["events"].count("detach"), 1)
        self.assertEqual(result["nativePageCount"], 0)
        self.assertEqual(result["phase"], "native-page")
        self.assertIs(result["seamsUnchanged"], True)
        self.assertEqual(result["timers"], [{"delay": 1000, "cleared": True}])
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_valid_optional_metadata_preserves_original_native_admission(self):
        data = native_receipt()
        data["nativeCapabilityObservation"] = capability_observation()
        gate.validate_native(data)
        data["nativePageCount"] = 0
        with self.assertRaises(ValueError):
            gate.validate_native(data)

    def test_foreign_documents_do_not_become_owned_observations(self):
        result = run_actual_native_page_failure("foreign")
        self.assertEqual(sum(result["observation"]["cdp"]["targetCounts"].values()), 0)
        self.assertEqual(result["observation"]["views"]["windowCount"], 0)
        self.assertEqual(result["observation"]["views"]["visibility"], "unobserved")

    def test_unknown_shapes_types_and_capacity_fail_closed_without_private_values(self):
        for scenario, field in (
            ("unknown-type", "cdp"),
            ("target-shape", "cdp"),
            ("target-capacity", "cdp"),
            ("view-shape", "views"),
            ("view-capacity", "views"),
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure(scenario)
                self.assertEqual(result["observation"][field]["status"], "invalid")
                self.assertIs(result["sameOriginalError"], True)
                self.assertNotIn("PRIVATE", json.dumps(result))

    def test_missing_apis_and_faults_preserve_original_error_and_owned_detach(self):
        for scenario, field, status in (
            ("no-browser", "cdp", "unsupported"),
            ("getViews-missing", "views", "unsupported"),
            ("query-throw", "cdp", "failed"),
            ("view-throw", "views", "failed"),
            ("detach-throw", "cdp", "failed"),
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure(scenario)
                self.assertEqual(result["observation"][field]["status"], status)
                self.assertIs(result["sameOriginalError"], True)
                self.assertIs(result["seamsUnchanged"], True)
                self.assertNotIn("PRIVATE", json.dumps(result))
                if scenario not in {"no-browser"}:
                    self.assertEqual(result["events"].count("detach"), 1)

    def test_timeout_retires_late_sessions_without_late_queries_or_receipt_mutation(self):
        for scenario in ("late-session", "query-timeout"):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure(scenario)
                self.assertIs(result["sameOriginalError"], True)
                self.assertEqual(result["observation"]["cdp"]["status"], "timed-out")
                self.assertEqual(result["events"].count("detach"), 1)
                self.assertEqual(result["events"].count("query"), int(scenario == "query-timeout"))
                self.assertEqual(result["timers"], [{"delay": 1000, "cleared": True}])

    def test_passed_page_poll_never_runs_the_observer_and_expiry_never_starts_queries(self):
        passed = run_actual_native_page_failure("page-pass")
        self.assertIs(passed["caught"], False)
        self.assertIsNone(passed["observation"])
        self.assertEqual(passed["events"], [])
        expired = run_actual_native_page_failure("expired")
        self.assertIs(expired["sameOriginalError"], True)
        self.assertEqual(expired["observation"]["cdp"]["status"], "timed-out")
        self.assertEqual(expired["events"], [])

    def test_unexpected_observer_or_receipt_fault_can_never_replace_original_error(self):
        for scenario in ("observer-fault", "receipt-fault"):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure(scenario)
                self.assertIs(result["sameOriginalError"], True)

    def test_missing_context_cannot_replace_the_original_page_failure(self):
        result = run_actual_native_page_failure("missing-native-context")
        self.assertIs(result["sameOriginalError"], True)
        self.assertEqual(result["observation"]["cdp"]["status"], "observed")
        self.assertIs(result["observation"]["inputs"]["nativeWindowIdValid"], False)
        self.assertIsNone(result["observation"]["views"]["windowIdsEqual"])

    def test_invalid_scope_is_refused_without_coercion_or_public_api_calls(self):
        result = run_actual_native_page_failure("invalid-scope")
        self.assertIs(result["sameOriginalError"], True)
        self.assertEqual(result["observation"]["cdp"]["status"], "invalid")
        self.assertEqual(result["events"], [])

    def test_queries_share_only_the_remaining_original_window(self):
        result = run_actual_native_page_failure("short-window")
        self.assertIs(result["sameOriginalError"], True)
        self.assertEqual(result["observation"], capability_observation())
        self.assertEqual(result["timers"], [{"delay": 25, "cleared": True}])

    def test_timer_is_armed_before_either_public_query_starts(self):
        result = run_actual_native_page_failure()
        self.assertNotIn("unbounded-start", result["events"])

    def test_projection_requires_exact_closed_types_and_never_copies_private_values(self):
        self.assertEqual(gate.public_native_capability_observation({}), {"availability": "missing"})
        self.assertEqual(
            gate.public_native_capability_observation({"nativeCapabilityObservation": capability_observation()}),
            {"availability": "present", **capability_observation()},
        )
        for field, value in (
            ("status", "PRIVATE"),
            ("targetCounts", {"PRIVATE": 1}),
            ("sessionDetached", "PRIVATE"),
            ("privateError", "PRIVATE"),
        ):
            data = native_receipt()
            data["nativeCapabilityObservation"] = capability_observation()
            data["nativeCapabilityObservation"]["cdp"][field] = value
            self.assertEqual(gate.public_native_capability_observation(data), {"availability": "invalid"})
        for field, value in (("windowCount", True), ("windowCount", 9), ("visibility", "PRIVATE"), ("focused", 1)):
            data = {"nativeCapabilityObservation": capability_observation()}
            data["nativeCapabilityObservation"]["views"][field] = value
            self.assertEqual(gate.public_native_capability_observation(data), {"availability": "invalid"})

    def test_wrapper_projects_optional_metadata_before_original_failure(self):
        source = DRIVER.read_text(encoding="utf-8")
        self.assertLess(
            source.index('capsule["nativeCapabilityObservation"] = public_native_capability_observation(raw)'),
            source.index("if exitcode != 0:"),
        )
        self.assertIn('"nativeCapabilityObservation": {"availability": "missing"}', source)

    def test_projection_refuses_partial_numeric_and_ambiguous_state_claims(self):
        variants = []
        for count in (True, -1, 9):
            value = capability_observation()
            value["cdp"]["targetCounts"]["page"] = count
            variants.append(value)
        value = capability_observation()
        value["cdp"]["sessionDetached"] = False
        variants.append(value)
        for count in (0, 2):
            value = capability_observation()
            value["views"]["windowCount"] = count
            variants.append(value)
        value = capability_observation()
        value["views"]["privateText"] = "PRIVATE"
        variants.append(value)
        for value in variants + [None, False, [], {"privateText": "PRIVATE"}]:
            with self.subTest(value=value):
                data = native_receipt()
                data["nativeCapabilityObservation"] = value
                self.assertEqual(gate.public_native_capability_observation(data), {"availability": "invalid"})
                with self.assertRaises(ValueError):
                    gate.validate_native(data)


def target_facts(reference="unique"):
    """Literal closed oracle for one native target and one same-context reference."""
    value = {
        "optionsTargets": 1,
        "optionsReference": "unique",
        "contextValid": 1,
        "contextMissing": 0,
        "contextInvalid": 0,
        "attachedTrue": 1,
        "attachedFalse": 0,
        "attachedUnknown": 0,
        "subtypePresent": 1,
        "subtypeAbsent": 0,
        "subtypeInvalid": 0,
        "sameContext": 1,
        "differentContext": 0,
        "unknownContext": 0,
    }
    if reference == "missing":
        value.update(
            optionsTargets=0,
            optionsReference="missing",
            contextValid=0,
            contextMissing=1,
            attachedTrue=0,
            attachedUnknown=1,
            subtypePresent=0,
            subtypeAbsent=1,
            sameContext=0,
            unknownContext=1,
        )
    return value


def public_page_observation():
    """Literal public-Page snapshot; no Page/target identity substitute."""
    return {
        "status": "observed",
        "total": 3,
        "sidepanel": 0,
        "options": 1,
        "empty": 1,
        "other": 1,
        "pageEvents": 1,
        "closedPages": 1,
        "sidepanelSeenPages": 1,
        "listenerCleanup": True,
    }


def run_actual_public_page_observation(scenario="owned"):
    """Execute only the actual synchronous helper in a fixed owned Node VM."""
    source = DRIVER.with_suffix(".spec.cjs").read_text(encoding="utf-8")
    start = source.index("const NATIVE_CAPABILITY_TYPES")
    helpers = source[start : source.index("\ntest(title,", start)]
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("The existing Node executable is required for pure Page controls")
    script = r"""
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const vm = require('node:vm')
const input = JSON.parse(readFileSync(0, 'utf8'))
const extensionId = 'a'.repeat(32)
const privateValue = 'PRIVATE-url-id-title-document-error'
const mode = input.scenario
let waits = 0
class Events {
  constructor() { this.listeners = new Map() }
  on(name, listener) {
    const rows = this.listeners.get(name) || new Set()
    rows.add(listener); this.listeners.set(name, rows); return this
  }
  off(name, listener) { this.listeners.get(name)?.delete(listener); return this }
  emit(name, ...args) { for (const listener of [...(this.listeners.get(name) || [])]) listener(...args) }
  count() { return [...this.listeners.values()].reduce((sum, rows) => sum + rows.size, 0) }
}
const allPages = []
class OwnedPage extends Events {
  constructor(value) { super(); this.value = value; this.frame = {}; allPages.push(this) }
  url() { return this.value }
  mainFrame() { return this.frame }
  navigate(value) { this.value = value; this.emit('framenavigated', this.frame) }
  title() { throw new Error('Title inspection is forbidden') }
  evaluate() { throw new Error('Page evaluation is forbidden') }
  bringToFront() { throw new Error('Page activation is forbidden') }
}
const options = new OwnedPage(`chrome-extension://${extensionId}/options.html#/settings`)
const empty = new OwnedPage('about:blank')
const foreign = new OwnedPage(`https://private.invalid/${privateValue}`)
const panel = new OwnedPage(`chrome-extension://${extensionId}/sidepanel.html#/`)
const context = new Events()
let pages = [options, empty, foreign]
context.pages = () => [...pages]
if (mode === 'initial-capacity') pages = Array.from({ length: 17 }, () => new OwnedPage('about:blank'))
if (mode === 'duplicate-pages') pages.push(empty)
if (mode === 'invalid-url') foreign.value = 'not a URL'
if (mode === 'colon-url') foreign.value = ':'
if (mode === 'url-throws') foreign.url = () => { throw new Error(privateValue) }
if (mode === 'partial-on-throws') {
  const on = empty.on
  empty.on = function(name, listener) {
    on.call(this, name, listener)
    if (name === 'framenavigated') throw new Error(privateValue)
    return this
  }
}
if (mode === 'off-throws') {
  const off = empty.off
  empty.off = function(name, listener) {
    off.call(this, name, listener)
    if (name === 'close') throw new Error(privateValue)
    return this
  }
}
let foreignCalls = 0
const foreignListener = () => { foreignCalls += 1 }
context.on('page', foreignListener)
const sandbox = { context, extensionId, URL, result: null,
  setTimeout() { waits += 1; throw new Error('No timer is permitted') },
  performance: { now() { throw new Error('No clock is needed') } } }
vm.runInNewContext(input.helpers + '\nresult = typeof observePublicPages === "function" ? observePublicPages(context, extensionId) : null', sandbox, { timeout: 1000 })
if (sandbox.result) {
  if (mode === 'subframe') panel.value = 'about:blank'
  pages.push(panel); context.emit('page', panel)
  if (mode === 'duplicate-events') context.emit('page', panel)
  if (mode === 'event-capacity') for (let index = 0; index < 16; index += 1) {
    context.emit('page', new OwnedPage('about:blank'))
  }
  if (mode === 'subframe') {
    panel.value = 'about:blank'
    const subframe = { url() { throw new Error('Subframe URL inspection is forbidden') } }
    panel.emit('framenavigated', subframe)
  } else {
    panel.navigate('about:blank')
    panel.navigate(`chrome-extension://${extensionId}/sidepanel.html#/`)
  }
  if (mode === 'late-url') empty.value = `chrome-extension://${extensionId}/sidepanel.html#/`
  panel.emit('close'); panel.emit('close'); pages = pages.filter(page => page !== panel)
  const observation = sandbox.result.finish()
  const afterFinish = JSON.stringify(observation)
  context.emit('page', new OwnedPage(privateValue))
  panel.emit('close')
  process.stdout.write(JSON.stringify({ observation, waits, foreignCalls,
    ownedListenersRemaining: allPages.reduce((sum, page) => sum + page.count(), 0),
    contextListenersRemaining: context.count(), stableAfterFinish: afterFinish === JSON.stringify(observation),
    sameFinishObject: sandbox.result.finish() === observation }))
} else process.stdout.write(JSON.stringify({ observation: null, waits }))
"""
    result = subprocess.run(
        [node, "--input-type=commonjs", "--eval", script],
        input=json.dumps({"helpers": helpers, "scenario": scenario}),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
        env={key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR") if key in os.environ},
    )
    return json.loads(result.stdout)


class NativeTargetAndPublicPageCountsTests(unittest.TestCase):
    def test_actual_cdp_response_reports_closed_context_attachment_and_subtype_facts(self):
        result = run_actual_native_page_failure("target-facts-owned")
        self.assertEqual(result["observation"]["cdp"].get("targetFacts"), target_facts())
        self.assertIs(result["sameOriginalError"], True)
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_actual_public_page_helper_partitions_and_retires_only_owned_listeners(self):
        result = run_actual_public_page_observation()
        self.assertEqual(result["observation"], public_page_observation())
        self.assertEqual((result["ownedListenersRemaining"], result["contextListenersRemaining"]), (0, 1))
        self.assertEqual((result["waits"], result["foreignCalls"]), (0, 2))
        self.assertIs(result["stableAfterFinish"], True)
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_extended_closed_schema_keeps_original_matching_page_failure(self):
        observed = capability_observation()
        observed["cdp"]["targetFacts"] = target_facts()
        observed["views"]["focused"] = True
        self.assertEqual(
            gate.public_native_capability_observation({"nativeCapabilityObservation": observed}),
            {"availability": "present", **observed},
        )
        data = native_receipt()
        pages = public_page_observation()
        pages.update(sidepanel=1, empty=0)
        data.update(nativeCapabilityObservation=observed, publicPageObservation=pages)
        gate.validate_native(data)
        data["nativePageCount"] = 0
        with self.assertRaises(ValueError):
            gate.validate_native(data)

    def test_missing_ambiguous_and_invalid_options_never_prove_context_equality(self):
        for scenario, count, reference in (
            ("missing-options", 0, "missing"),
            ("ambiguous-options", 2, "ambiguous"),
            ("invalid-reference", 1, "invalid"),
            ("nonpage-reference", 1, "invalid"),
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure("target-facts-" + scenario)
                expected = target_facts()
                expected.update(optionsTargets=count, optionsReference=reference, sameContext=0, unknownContext=1)
                self.assertEqual(result["observation"]["cdp"]["targetFacts"], expected)
                self.assertIs(result["sameOriginalError"], True)
                self.assertEqual(result["events"].count("query"), 1)

    def test_actual_target_metadata_is_strict_and_order_independent(self):
        changes = {
            "missing-context": {"contextValid": 0, "contextMissing": 1, "sameContext": 0, "unknownContext": 1},
            "invalid-context": {"contextValid": 0, "contextInvalid": 1, "sameContext": 0, "unknownContext": 1},
            "different-context": {"sameContext": 0, "differentContext": 1},
            "unknown-attached": {"attachedTrue": 0, "attachedUnknown": 1},
            "detached": {"attachedTrue": 0, "attachedFalse": 1},
            "invalid-subtype": {"subtypePresent": 0, "subtypeInvalid": 1},
            "absent-subtype": {"subtypePresent": 0, "subtypeAbsent": 1},
            "options-first": {},
            "foreign-getters": {},
        }
        for scenario, change in changes.items():
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure("target-facts-" + scenario)
                expected = target_facts()
                expected.update(change)
                self.assertEqual(result["observation"]["cdp"]["targetFacts"], expected)
                self.assertEqual(result["events"].count("query"), 1)
                self.assertEqual(result["events"].count("detach"), 1)
                self.assertNotIn("PRIVATE", json.dumps(result))

    def test_target_metadata_faults_and_capacity_remain_unknown_and_preserve_primary_failure(self):
        for scenario in ("throwing-context", "options-capacity"):
            with self.subTest(scenario=scenario):
                result = run_actual_native_page_failure("target-facts-" + scenario)
                self.assertEqual(result["observation"]["cdp"]["status"], "invalid")
                self.assertIsNone(result["observation"]["cdp"]["targetFacts"])
                self.assertIsNone(result["observation"]["cdp"]["targetCounts"])
                self.assertIs(result["sameOriginalError"], True)
                self.assertEqual(result["events"].count("detach"), 1)
                self.assertNotIn("PRIVATE", json.dumps(result))

    def test_target_schema_rejects_missing_raw_bool_overflow_and_inconsistent_facts(self):
        variants = []
        for field, value in (
            ("optionsTargets", True),
            ("optionsTargets", 9),
            ("optionsTargets", -1),
            ("optionsReference", []),
            ("optionsReference", "PRIVATE"),
            ("contextValid", 1.0),
            ("contextValid", 2),
            ("sameContext", 0),
            ("optionsReference", "missing"),
            ("optionsReference", "ambiguous"),
            ("optionsReference", "invalid"),
        ):
            value_copy = target_facts()
            value_copy[field] = value
            variants.append(value_copy)
        missing = target_facts()
        del missing["attachedUnknown"]
        variants.extend((missing, {**target_facts(), "browserContextId": "PRIVATE"}, None, [], False))
        for facts in variants:
            with self.subTest(facts=facts):
                observed = capability_observation()
                observed["cdp"]["targetFacts"] = facts
                data = native_receipt()
                data["nativeCapabilityObservation"] = observed
                self.assertEqual(gate.public_native_capability_observation(data), {"availability": "invalid"})
                with self.assertRaises(ValueError):
                    gate.validate_native(data)

    def test_duplicate_notifications_are_bounded_unique_lifecycle_facts(self):
        result = run_actual_public_page_observation("duplicate-events")
        expected = public_page_observation()
        expected["pageEvents"] = 2
        self.assertEqual(result["observation"], expected)
        self.assertEqual(result["foreignCalls"], 3)
        self.assertEqual((result["ownedListenersRemaining"], result["contextListenersRemaining"]), (0, 1))
        self.assertIs(result["sameFinishObject"], True)

    def test_subframes_do_not_count_as_mainframe_navigation_and_final_snapshot_sees_late_url(self):
        for scenario, changes in (
            ("subframe", {"sidepanelSeenPages": 0}),
            ("late-url", {"sidepanel": 1, "empty": 0, "sidepanelSeenPages": 2}),
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_public_page_observation(scenario)
                expected = public_page_observation()
                expected.update(changes)
                self.assertEqual(result["observation"], expected)
                self.assertEqual((result["ownedListenersRemaining"], result["contextListenersRemaining"]), (0, 1))
                self.assertEqual(result["waits"], 0)

    def test_public_page_faults_and_bounds_are_invalid_and_attempt_all_owned_listener_cleanup(self):
        for scenario in (
            "initial-capacity",
            "event-capacity",
            "duplicate-pages",
            "invalid-url",
            "url-throws",
            "partial-on-throws",
            "off-throws",
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_public_page_observation(scenario)
                expected = dict.fromkeys(gate.PUBLIC_PAGE_COUNTS)
                expected.update(status="invalid", listenerCleanup=scenario != "off-throws")
                self.assertEqual(result["observation"], expected)
                self.assertEqual((result["ownedListenersRemaining"], result["contextListenersRemaining"]), (0, 1))
                self.assertEqual(result["waits"], 0)
                self.assertIs(result["stableAfterFinish"], True)
                self.assertNotIn("PRIVATE", json.dumps(result))
                data = native_receipt()
                data["publicPageObservation"] = result["observation"]
                self.assertEqual(gate.public_page_observation(data), {"availability": "present", **expected})
                with self.assertRaises(ValueError):
                    gate.validate_native(data)

    def test_public_page_schema_rejects_open_fields_noninteger_counts_and_false_cleanup(self):
        variants = []
        for field, value in (
            ("total", True),
            ("total", 3.0),
            ("total", -1),
            ("total", 17),
            ("total", 2),
            ("sidepanelSeenPages", -1),
            ("sidepanel", 1),
            ("status", []),
            ("status", "PRIVATE"),
            ("listenerCleanup", False),
            ("listenerCleanup", 1),
        ):
            value_copy = public_page_observation()
            value_copy[field] = value
            variants.append(value_copy)
        missing = public_page_observation()
        del missing["closedPages"]
        unobserved_seen = public_page_observation()
        unobserved_seen.update(sidepanel=1, empty=0, sidepanelSeenPages=0)
        false_invalid = public_page_observation()
        false_invalid["status"] = "invalid"
        variants.extend(
            (missing, unobserved_seen, false_invalid, {**public_page_observation(), "url": "PRIVATE"}, None, [], False)
        )
        for value in variants:
            with self.subTest(value=value):
                data = native_receipt()
                data["publicPageObservation"] = value
                self.assertEqual(gate.public_page_observation(data), {"availability": "invalid"})
                with self.assertRaises(ValueError):
                    gate.validate_native(data)

    def test_observation_is_stopped_before_original_context_cleanup_without_new_waits(self):
        source = DRIVER.with_suffix(".spec.cjs").read_text(encoding="utf-8")
        self.assertLess(source.index("publicPageObserver.finish()"), source.index("await context.close()"))
        self.assertIn("receipt.publicPageObservation = publicPageObserver.finish()", source)
        wrapper = DRIVER.read_text(encoding="utf-8")
        self.assertLess(
            wrapper.index('capsule["publicPageObservation"] = public_page_observation(raw)'),
            wrapper.index("if exitcode != 0:"),
        )

    def test_colon_url_is_invalid_and_listener_cleanup_cannot_qualify_it(self):
        result = run_actual_public_page_observation("colon-url")
        expected = dict.fromkeys(gate.PUBLIC_PAGE_COUNTS)
        expected.update(status="invalid", listenerCleanup=True)
        self.assertEqual(result["observation"], expected)
        self.assertEqual((result["ownedListenersRemaining"], result["contextListenersRemaining"]), (0, 1))
        self.assertEqual((result["waits"], result["foreignCalls"]), (0, 2))
        self.assertIs(result["stableAfterFinish"], True)
        self.assertIs(result["sameFinishObject"], True)
        self.assertNotIn("PRIVATE", json.dumps(result))
        data = native_receipt()
        data["publicPageObservation"] = result["observation"]
        with self.assertRaises(ValueError):
            gate.validate_native(data)


def run_actual_instrumented_boundary(scenario="valid"):
    """Run actual Settings/identity/finally source with owned inert receivers.

    Launch/artifact acquisition/resource I/O are excluded. No installed module
    or real browser/worker/native availability is modeled as qualified.
    """
    source = DRIVER.with_suffix(".spec.cjs").read_text(encoding="utf-8")
    start = source.index("function prepareManifestComparison")
    helpers = source[start : source.index("\ntest(title,", start)]
    start = source.index("    receipt.phase = 'settings-ui'")
    boundary = source[start : source.index("    receipt.phase = 'resource-readback'", start)]
    cleanup = source[source.rindex("  } catch (error) {") : source.rindex("\n})")]
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Existing Node is required; unavailable setup is not RED")
    script = r"""
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const { EventEmitter } = require('node:events')
const path = require('node:path'), vm = require('node:vm')
const input = JSON.parse(readFileSync(0, 'utf8')), mode = input.scenario
const events = [], timers = [], handles = [], sessions = [], ports = []
const extensionId = 'a'.repeat(32), origin = 'chrome-extension://' + extensionId
const documentId = '00000000-0000-4000-8000-000000000001'
const originalError = Object.freeze(Object.defineProperty({}, 'message', { get() { throw new Error('Private error read') } }))
let now = 0, nativeCreated = false, physicalClosed = false, connected = true, written, lateConnect
const listenerSet = new Set()
const nativeRows = [{ contextType:'SIDE_PANEL',contextId:'native-context',documentId,
  documentUrl:origin+'/sidepanel.html#/',windowId:7 }]
const documentObject = { visibilityState:'visible',hasFocus:()=>true }
function port(kind) {
  const value = { closed:false,disconnect() { events.push(kind+'-disconnect');value.closed=true } }
  ports.push(value);return value
}
const chrome = {
  runtime:{
    onConnect:{ addListener(fn) { events.push('listener-add');listenerSet.add(fn) },
      removeListener(fn) { events.push('listener-remove');if(mode!=='listener-noop') listenerSet.delete(fn) },
      hasListener(fn) { return listenerSet.has(fn) } },
    connect(settings) {
      events.push('native-connect')
      const sender = { id:extensionId,url:nativeRows[0].documentUrl,documentId }
      if(mode==='missing-sender-document') delete sender.documentId
      if(mode==='foreign-sender-document') sender.documentId='00000000-0000-4000-8000-000000000002'
      const receiver=Object.assign(port('receiver'),{name:settings.name,sender}),initiator=port('initiator')
      Promise.resolve().then(()=>{
        events.push('production-callbacks-observed')
        for(const fn of listenerSet) fn(receiver)
        if(mode==='duplicate-port') for(const fn of listenerSet) fn(Object.assign(port('receiver'),{name:settings.name,sender}))
      })
      return initiator
    },
    getContexts() { return Promise.resolve(nativeCreated?nativeRows:[]) },
  },
  windows:{ getCurrent:()=>Promise.resolve({id:7}) },
  tabs:{ getCurrent:()=>Promise.resolve(undefined) },
  extension:{ getViews:()=>[{location:{href:nativeRows[0].documentUrl},document:documentObject}] },
}
function unwrap(value) {
  if(value&&value.__handle) return value.value
  if(value&&Object.getPrototypeOf(value)===Object.prototype) return Object.fromEntries(Object.entries(value).map(([key,item])=>[key,unwrap(item)]))
  return value
}
function evaluate(fn,arg,page) {
  const doc=mode==='changed-document'&&events.includes('native-connect')?{}:documentObject
  return vm.runInNewContext('('+fn.toString()+')(argument)',{
    chrome,document:doc,location:{href:page.url()},URL,argument:unwrap(arg),
  },{timeout:1000})
}
function handle(value,page) {
  const result={__handle:true,value,disposed:false,
    evaluate(fn,arg) { return Promise.resolve(vm.runInNewContext('('+fn.toString()+')(value,argument)',{
      value,argument:unwrap(arg),document:mode==='changed-document'&&events.includes('native-connect')?{}:documentObject,
      chrome,location:{href:page.url()},URL,
    },{timeout:1000})) },
    dispose() { events.push('handle-dispose');result.disposed=true;return Promise.resolve() },
  }
  handles.push(result);return result
}
function page(kind) {
  const result={url:()=>origin+'/'+kind+'.html'+(kind==='options'?'#/settings':'#/'),
    on() {},off() {},mainFrame() { return result },
    goto(url,settings) { assert.equal(settings.timeout,15000);events.push('options-goto');return Promise.resolve() },
    getByRole(role,settings) {
      assert.equal(role,'button');assert.equal(settings.name,'Switch to Sidebar');assert.equal(settings.exact,true)
      return {click(settings) { assert.equal(settings.timeout,15000);events.push('settings-click');nativeCreated=true;if(mode==='expired-after-click') now=1001;return Promise.resolve() }}
    },
    locator(selector) { assert.equal(selector,'body');return {click(settings) {assert.equal(settings.timeout,15000);events.push('panel-body-click');return Promise.resolve()}} },
    evaluate(fn,arg) {return Promise.resolve(evaluate(fn,arg,result))},
    evaluateHandle(fn,arg) {events.push(kind+'-handle');return Promise.resolve(handle(evaluate(fn,arg,result),result))},
  }
  return result
}
const options=page('options'),panel=page('sidepanel')
function session(pageValue) {
  const result={detached:false,
    send(method) {
      if(method==='Browser.getVersion') return Promise.resolve({product:'Chrome/159.0.8154.6'})
      if(method==='Target.getTargets') return Promise.resolve({targetInfos:[
        {type:'page',targetId:'options-target',browserContextId:'physical-context',url:options.url()},
        ...(nativeCreated?[{type:'page',targetId:'native-target',browserContextId:'physical-context',url:panel.url()}]:[]),
      ]})
      assert.equal(method,'Target.getTargetInfo')
      const native=pageValue===panel;events.push(native?'native-target-query':'owner-target-query')
      return Promise.resolve({targetInfo:{type:'page',targetId:native?'native-target':'options-target',
        browserContextId:native&&mode==='foreign-target-context'?'foreign-context':'physical-context',
        url:native?panel.url():options.url()}})
    },
    detach() {events.push('session-detach');result.detached=true;return Promise.resolve()},
  }
  sessions.push(result);return result
}
const originalBrowser={version:()=>'159.0.8154.6',newBrowserCDPSession:()=>Promise.resolve(session())}
const context={pages:()=>[options,panel],browser:()=>originalBrowser,on() {},off() {},
  newCDPSession:pageValue=>Promise.resolve(session(pageValue)),
  close() {events.push('physical-close');physicalClosed=true;return Promise.resolve()}}
const driverContext={pages:()=>mode.startsWith('page-error')?[options]:[options,panel],on() {},off() {},newCDPSession:pageValue=>Promise.resolve(session(pageValue))}
const secondary={contexts:()=>[driverContext],isConnected:()=>connected,
  close() {events.push('secondary-close');if(!mode.includes('secondary-noop')) connected=false;return Promise.resolve()}}
const connectCalls=[]
const chromium={connectOverCDP(endpoint,settings) {
  events.push('public-reconnect');connectCalls.push({noDefaults:settings.noDefaults,timeout:settings.timeout})
  if(mode==='late-connect') return new Promise(resolve=>{lateConnect=()=>resolve(secondary)})
  return Promise.resolve(secondary)
}}
const stats={dev:1,ino:2,uid:1000,mode:0o40700,size:0,nlink:1,isDirectory:()=>true,isFile:()=>false,isSymbolicLink:()=>false}
const portFile=mode==='invalid-endpoint'?'32100\nws://foreign.invalid/devtools/browser/private':
  mode==='endpoint-overflow'?'x'.repeat(4097):'32100\n/devtools/browser/00000000-0000-4000-8000-000000000003'
const fileStats={...stats,ino:3,mode:0o100600,size:Buffer.byteLength(portFile),isDirectory:()=>false,isFile:()=>true}
const http={get(settings,callback) {
  events.push('endpoint-descriptors');assert.equal(settings.hostname,'127.0.0.1');assert.equal(settings.path,'/json/list');assert.equal(settings.port,32100)
  const request=new EventEmitter();request.destroy=()=>events.push('request-destroy')
  const response=new EventEmitter();response.statusCode=200;response.headers={};response.destroy=()=>events.push('response-destroy')
  Promise.resolve().then(()=>{callback(response);response.emit('data',Buffer.from(JSON.stringify([
    {id:mode==='foreign-descriptor'?'foreign-target':'options-target',type:'page',url:options.url(),webSocketDebuggerUrl:'ws://127.0.0.1:32100/devtools/page/options-target'},
  ])));response.emit('end')})
  return request
}}
function expect(value) {
  return {toBe(expected) {assert.equal(value,expected)},async toBeVisible(settings) {assert.equal(settings.timeout,15000)},async toBeEnabled() {}}
}
expect.poll=(callback,settings)=>({async toBe(expected) {assert.equal(settings.timeout,15000);if(await callback()!==expected) throw originalError}})
const receipt={phase:'settings-ui',nativeContexts:[],sameUrlTabContexts:0,nativePageCount:0,pageErrors:0,
  launchObservation:{outcome:'passed'},contextClosed:false,artifactVerifiedAfter:false}
const sandbox={URL,Buffer,path,http,chromium,context,options,panel,receipt,extensionId,origin,expect,chrome,
  worker:{evaluate:fn=>Promise.resolve(evaluate(fn,undefined,options))},
  before:{},extensionDir:'/owned/artifact',publicPageObserver:null,nativeDriver:null,primaryError:null,
  nativeLaunchBinding:{profile:'/owned/profile',profileIdentity:{dev:1,ino:2,uid:1000},check:()=>true},
  nativeCapabilityDeadline:mode==='expired-owner'?-1:180000,observeErrors() {},
  process:{env:{UAT_NATIVE_PROFILE:'/owned/profile',UAT_NATIVE_DRIVER_PROFILE:'public-cdp-onconnect-instrumented',HOME:'/owned'},platform:'linux',geteuid:()=>1000},
  performance:{now:()=>now},
  setTimeout(fn,delay) {timers.push({fn,delay,cleared:false});return timers.length},
  clearTimeout(id) {timers[id-1].cleared=true},
  randomBytes:()=>Buffer.alloc(16,1),fsConstants:{O_RDONLY:0,O_NOFOLLOW:1},
  lstatSync:p=>p.endsWith('DevToolsActivePort')?
    mode==='endpoint-replaced-after-connect'&&events.includes('public-reconnect')?{...fileStats,ino:4}:fileStats:stats,
  realpathSync:p=>p,readdirSync:()=>[],
  openSync:()=>4,fstatSync:()=>fileStats,closeSync() {},readFileSync:()=>portFile,
  readSync(fd,buffer) {return buffer.write(portFile)},
  verifyArtifactSeal() {events.push('artifact-verify')},
  writeFileSync(file,value) {written=JSON.parse(value)},
}
sandbox.process.env.UAT_NATIVE_RECEIPT='/owned/receipt'
let caught=false,sameOriginalError=false,exceptionClass=null
const work=vm.runInNewContext(input.helpers+'\n(async()=>{try {\n'+input.boundary+'\n'+input.cleanup+'\n})()',sandbox,{timeout:1000})
const finish=Promise.resolve(work).then(()=>{},error=>{caught=true;sameOriginalError=error===originalError;exceptionClass=error?.name??'unclassified'})
;(async()=>{
  if(mode==='late-connect') {
    for(let i=0;i<80;i+=1) await Promise.resolve()
    now=1001;for(const timer of timers) if(!timer.cleared) timer.fn()
    for(let i=0;i<80;i+=1) await Promise.resolve()
    if(lateConnect) lateConnect()
  }
  await finish;for(let i=0;i<80;i+=1) await Promise.resolve()
  process.stdout.write(JSON.stringify({caught,sameOriginalError,exceptionClass,connectCalls,events,
    bodyClicks:events.filter(value=>value==='panel-body-click').length,physicalClosed,secondaryRetired:!connected,
    listenerCount:listenerSet.size,portCount:ports.length,openPorts:ports.filter(value=>!value.closed).length,
    undisposedHandles:handles.filter(value=>!value.disposed).length,attachedSessions:sessions.filter(value=>!value.detached).length,
    observation:written?.instrumentedDriverObservation??null}))
})().catch(()=>{process.exitCode=1})
"""
    result = subprocess.run(
        [node, "--input-type=commonjs", "--eval", script],
        input=json.dumps({"scenario": scenario, "helpers": helpers, "boundary": boundary, "cleanup": cleanup}),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
        env={key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR") if key in os.environ},
    )
    return json.loads(result.stdout)


def instrumented_driver_observation():
    """Literal completed protocol facts, never a hosted/native result."""
    return {
        "profile": "public-cdp-onconnect-instrumented",
        "status": "ready",
        "checkpoint": "actions",
        "reason": "none",
        "workerContinuity": "unknown",
        "workerLifecycleEffects": "unverified",
        "runtimeBound": True,
        "ownerEndpointMatched": True,
        "targetContextMatched": True,
        "senderDocumentMatched": True,
        "documentStable": True,
        "listenerRetired": True,
        "receiverPortsRetired": True,
        "initiatorRetired": True,
        "proofHandlesRetired": True,
        "proofRetired": True,
        "secondaryRetired": True,
        "withinAllowance": True,
        "connectAttempts": 1,
        "noDefaults": True,
        "originalOwnerPageCount": 0,
    }


class InstrumentedNativeDriverTests(unittest.TestCase):
    def test_valid_instrumented_receipt_preserves_every_original_native_guard(self):
        data = native_receipt()
        data["instrumentedDriverObservation"] = instrumented_driver_observation()
        gate.validate_native(data)

    def test_actual_case_orders_owner_before_click_and_one_public_reconnect(self):
        result = run_actual_instrumented_boundary()
        self.assertIs(result["caught"], False)
        self.assertEqual(len(result["connectCalls"]), 1)
        self.assertIs(result["connectCalls"][0]["noDefaults"], True)
        self.assertGreater(result["connectCalls"][0]["timeout"], 0)
        self.assertLessEqual(result["connectCalls"][0]["timeout"], 1000)
        self.assertLess(result["events"].index("owner-target-query"), result["events"].index("settings-click"))
        self.assertLess(result["events"].index("settings-click"), result["events"].index("public-reconnect"))
        self.assertEqual(result["bodyClicks"], 1)
        click = result["events"].index("panel-body-click")
        for event in ("listener-remove", "receiver-disconnect", "initiator-disconnect", "handle-dispose"):
            self.assertLess(max(index for index, value in enumerate(result["events"]) if value == event), click)
        self.assertEqual(
            (result["listenerCount"], result["openPorts"], result["undisposedHandles"], result["attachedSessions"]),
            (0, 0, 0, 0),
        )
        self.assertIs(result["physicalClosed"], True)
        self.assertIs(result["secondaryRetired"], True)
        self.assertLess(result["events"].index("secondary-close"), result["events"].index("physical-close"))

    def test_actual_case_refuses_missing_sender_document_before_panel_action(self):
        result = run_actual_instrumented_boundary("missing-sender-document")
        self.assertIs(result["caught"], True)
        self.assertEqual(result["bodyClicks"], 0)
        self.assertIs(result["physicalClosed"], True)

    def test_actual_case_refuses_document_or_context_substitution(self):
        for scenario in ("changed-document", "foreign-target-context"):
            with self.subTest(scenario=scenario):
                result = run_actual_instrumented_boundary(scenario)
                self.assertIs(result["caught"], True)
                self.assertEqual(result["bodyClicks"], 0)

    def test_actual_case_rejects_duplicate_ports_and_keeps_unknown_cleanup_failed(self):
        for scenario in ("duplicate-port", "foreign-sender-document", "listener-noop"):
            with self.subTest(scenario=scenario):
                result = run_actual_instrumented_boundary(scenario)
                self.assertIs(result["caught"], True)
                self.assertEqual(result["bodyClicks"], 0)
                self.assertIs(result["physicalClosed"], True)
                self.assertIs(result["secondaryRetired"], True)
        result = run_actual_instrumented_boundary("listener-noop")
        self.assertEqual(result["listenerCount"], 1)
        self.assertIs(result["observation"]["listenerRetired"], False)

    def test_actual_case_retires_late_secondary_without_reconnect_or_new_allowance(self):
        result = run_actual_instrumented_boundary("late-connect")
        self.assertIs(result["caught"], True)
        self.assertEqual(len(result["connectCalls"]), 1)
        self.assertEqual(result["bodyClicks"], 0)
        self.assertIs(result["secondaryRetired"], True)
        self.assertIs(result["physicalClosed"], True)
        self.assertEqual(result["events"].count("secondary-close"), 1)

    def test_actual_case_cleanup_failure_cannot_replace_the_original_page_error(self):
        result = run_actual_instrumented_boundary("page-error-and-secondary-noop")
        self.assertIs(result["caught"], True)
        self.assertIs(result["sameOriginalError"], True)
        self.assertIs(result["physicalClosed"], True)
        self.assertIs(result["secondaryRetired"], False)
        self.assertIs(result["observation"]["secondaryRetired"], False)

    def test_actual_case_expires_before_added_dispatch_and_never_restarts_budget(self):
        for scenario in ("expired-owner", "expired-after-click"):
            with self.subTest(scenario=scenario):
                result = run_actual_instrumented_boundary(scenario)
                self.assertIs(result["caught"], True)
                self.assertEqual(result["connectCalls"], [])
                self.assertEqual(result["bodyClicks"], 0)
                self.assertIs(result["physicalClosed"], True)
        self.assertNotIn("owner-target-query", run_actual_instrumented_boundary("expired-owner")["events"])

    def test_actual_case_refuses_foreign_or_changed_endpoint_without_panel_action(self):
        for scenario in (
            "invalid-endpoint",
            "endpoint-overflow",
            "foreign-descriptor",
            "endpoint-replaced-after-connect",
        ):
            with self.subTest(scenario=scenario):
                result = run_actual_instrumented_boundary(scenario)
                self.assertIs(result["caught"], True)
                self.assertEqual(result["bodyClicks"], 0)
                self.assertIs(result["physicalClosed"], True)
                if scenario != "endpoint-replaced-after-connect":
                    self.assertNotIn("settings-click", result["events"])

    def test_projection_is_exact_private_and_cannot_credit_unknown_retirement(self):
        self.assertEqual(gate.public_instrumented_driver_observation({}), {"availability": "missing"})
        valid = instrumented_driver_observation()
        self.assertEqual(
            gate.public_instrumented_driver_observation({"instrumentedDriverObservation": valid}),
            {"availability": "present", **valid},
        )
        for key in valid:
            for replacement in (None, "PRIVATE-path-id-content-error", [], {}, 17):
                with self.subTest(key=key, replacement=replacement):
                    value = {**valid, key: replacement}
                    projected = gate.public_instrumented_driver_observation({"instrumentedDriverObservation": value})
                    self.assertEqual(projected, {"availability": "invalid"})
                    self.assertNotIn("PRIVATE", json.dumps(projected))
        for key in gate.DRIVER_BOOLEAN_FIELDS:
            value = {**valid, key: False}
            data = native_receipt()
            data["instrumentedDriverObservation"] = value
            with self.assertRaises(ValueError):
                gate.validate_native(data)
        value = {**valid, "private": "PRIVATE"}
        self.assertEqual(
            gate.public_instrumented_driver_observation({"instrumentedDriverObservation": value}),
            {"availability": "invalid"},
        )

    def test_profile_observation_never_replaces_any_original_native_oracle(self):
        for key, value in (("nativePageCount", 0), ("resourceReadbacks", []), ("contextClosed", False)):
            with self.subTest(key=key):
                data = native_receipt()
                data["instrumentedDriverObservation"] = instrumented_driver_observation()
                data[key] = value
                with self.assertRaises(ValueError):
                    gate.validate_native(data)
        result = run_actual_instrumented_boundary()
        self.assertEqual(result["observation"], {**instrumented_driver_observation(), "originalOwnerPageCount": 1})


if __name__ == "__main__":
    unittest.main()
