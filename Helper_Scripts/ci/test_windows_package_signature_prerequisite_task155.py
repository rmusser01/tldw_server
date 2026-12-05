"""Pure controls for the separate Task155 signature parent; no hosted runtime."""

import builtins
import copy
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class ForbiddenOperation(BaseException):
    """Make an attempted SDK/runtime start fatal rather than a skipped control."""


_original_import = builtins.__import__
_denied = (
    "tldw_Server_API",
    "chromadb",
    "torch",
    "transformers",
    "sentence_transformers",
    "openai",
    "anthropic",
    "sqlalchemy",
    "psycopg",
    "psycopg2",
    "httpx",
    "requests",
    "socket",
    "ssl",
    "ctypes",
    "subprocess",
    "threading",
    "multiprocessing",
    "asyncio",
)
_attempts = []
_direct = __name__ == "__main__"
_guard_active = _direct


def guarded_import(name, *args, **kwargs):
    """Reject application/SDK/runtime imports before loading the actual parent."""
    level = kwargs.get("level", args[3] if len(args) > 3 else 0)
    namespace = args[0] if args else kwargs.get("globals")
    root = ((namespace or {}).get("__package__", "") if level else name).partition(".")[0]
    if root not in sys.stdlib_module_names | {"__main__"} or any(
        name == item or name.startswith(item + ".") for item in _denied
    ):
        _attempts.append(name)
        raise ForbiddenOperation("Forbidden import")
    return _original_import(name, *args, **kwargs)


def refuse_start(event, _arguments):
    """Reject local process/network/FFI starts even through a preloaded module."""
    if _guard_active and event in {
        "subprocess.Popen",
        "socket.__new__",
        "socket.connect",
        "socket.bind",
        "ctypes.dlopen",
        "os.system",
        "os.fork",
        "os.posix_spawn",
    }:
        _attempts.append(event)
        raise ForbiddenOperation("Forbidden runtime operation")


if _direct:
    builtins.__import__ = guarded_import
    sys.addaudithook(refuse_start)
_spec = importlib.util.spec_from_file_location(
    "task155_signature_parent", Path(__file__).with_name("windows_package_signature_prerequisite_task155.py")
)
parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent)


def complete_reply(pins):
    """Use public serialized values, never fake a NuGet assembly or SDK module."""
    return {
        "schema": "task155-managed-signatures-v1",
        "status": "verified",
        "reason": "none",
        "cleanupConfirmed": True,
        "primaryErrorClass": "none",
        "platform": {"powershell": "7.6.10", "dotnet": "10.0.0", "windows": "10.0.26100.0"},
        "policy": dict(parent.POLICY),
        "telemetry": {"beforeConstruction": True, "beforePackages": [True, True, True], "after": True},
        "assemblies": [
            {
                "name": name.removesuffix(".dll"),
                "identity": name.removesuffix(".dll")
                + ", Version=6.11.2.1, Culture=neutral, PublicKeyToken=31bf3856ad364e35",
                "root": "sdk8",
                "file": name,
                "sha256": digest,
                "bytes": 100,
                "scope": "nuget-pinned",
                "locationBound": True,
            }
            for name, digest in parent.NUGET_HASHES.items()
        ],
        "closure": {"complete": True, "unloadedReferences": 0, "scope": "loaded-before-and-after-verification"},
        "controls": dict(parent.CONTROL_FACTS),
        "packages": [
            {
                "label": pin["label"],
                "id": pin["id"],
                "version": pin["version"],
                "bytes": pin["bytes"],
                "sha512": pin["sha512"],
                "canVerify": True,
                "signed": True,
                "valid": True,
                "providers": [
                    {"kind": "integrity", "trust": "Valid", "errors": 0},
                    {"kind": "trust", "trust": "Valid", "errors": 0},
                ],
            }
            for pin in pins
        ],
    }


def capacity_reply(pins, count, *, maximal=False):
    """Serialized consumer inputs only; no installed assembly or SDK is modeled."""
    reply = complete_reply(pins)
    for index in range(count - len(reply["assemblies"])):
        name = f"System.CapacityRecord{index:03d}"
        if maximal:
            name += "N" * (128 - len(name))
        identity = name + ", Version=1.0.0.0, Culture=neutral"
        if maximal:
            identity += " " * (512 - len(identity))
        reply["assemblies"].append(
            {
                "name": name,
                "identity": identity,
                "root": "powershell",
                "file": name + ".dll",
                "sha256": "a" * 64,
                "bytes": 104857600 if maximal else 1234,
                "scope": "platform",
                "locationBound": True,
            }
        )
    return reply


def canonical_pins():
    """Read the exact owned frozen source as data only; do not import it."""
    source = Path(__file__).with_name("windows_anchored_contract_probe_task155.py").read_bytes()
    return parent.pins_from_source(source)


def hosted_context():
    """Closed Windows context data; never selects or starts a local runtime."""
    return {
        "GITHUB_ACTIONS": "true",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": parent.BRANCH,
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SHA": "a" * 40,
        "TASK155_OBSERVER": r"D:\a\observer",
        "TASK155_PIN_ROOT": r"D:\a\native-pins",
        "TASK155_PWSH": r"C:\Program Files\PowerShell\7\pwsh.exe",
        "RUNNER_TEMP": r"D:\a\_temp",
    }


class SignatureParentControls(unittest.TestCase):
    """Exercise the actual finite result consumer."""

    def test_complete_bound_three_package_result_is_accepted(self):
        pins = canonical_pins()
        raw = json.dumps(complete_reply(pins), separators=(",", ":")).encode()
        self.assertEqual(parent.read_reply(raw, pins)["status"], "verified")

    def test_canonical_pin_data_is_exact_and_never_imported(self):
        pins = canonical_pins()
        self.assertEqual(
            (tuple(pin["id"] for pin in pins), sum(pin["bytes"] for pin in pins)), (parent.PACKAGE_IDS, 328735958)
        )

    def test_changed_source_bytes_refuse_before_parsing(self):
        with self.assertRaises(parent.Refused):
            parent.pins_from_source(b"raise RuntimeError('must never execute')")

    def test_checkout_newline_conversion_does_not_relax_the_raw_pin_binding(self):
        source = Path(__file__).with_name("windows_anchored_contract_probe_task155.py").read_bytes()
        with self.assertRaises(parent.Refused):
            parent.pins_from_source(source.replace(b"\n", b"\r\n"))

    def test_literal_parser_refuses_a_call_without_executing_it(self):
        with self.assertRaises(parent.Refused):
            parent.literal_pins(b"PACKAGE_VERSION='10.0.28000.3231'\nPACKAGES=__import__('socket')\n")

    def test_literal_parser_refuses_duplicate_assignments(self):
        with self.assertRaises(parent.Refused):
            parent.literal_pins(b"PACKAGE_VERSION='10.0.28000.3231'\nPACKAGE_VERSION='bad'\nPACKAGES=()\n")

    def test_literal_parser_refuses_wrong_inventory(self):
        with self.assertRaises(parent.Refused):
            parent.literal_pins(b"PACKAGE_VERSION='10.0.28000.3231'\nPACKAGES=(('wrong',1,'bad'),)*3\n")

    def test_request_preserves_fixed_pins_and_remaining_budget(self):
        request = json.loads(parent.child_request(canonical_pins(), r"C:\runner-temp\task155-public-owned", 9.25))
        self.assertEqual((request["milliseconds"], request["packages"][0]["id"]), (9250, parent.PACKAGE_IDS[0]))

    def test_request_refuses_aliased_or_nonlocal_paths(self):
        for path in (r"\\server\share\task155", r"C:\runner-temp\..\private", "relative", "C:\\bad\x00path"):
            with self.subTest(path=path), self.assertRaises(parent.Refused):
                parent.child_request(canonical_pins(), path, 1)

    def test_request_refuses_changed_feed(self):
        pins = list(copy.deepcopy(canonical_pins()))
        pins[0]["url"] = "https://private.invalid/package.nupkg"
        with self.assertRaises(parent.Refused):
            parent.child_request(tuple(pins), r"C:\runner-temp\owned", 1)

    def test_request_refuses_expanded_or_invalid_budget(self):
        for value in (0, -1, 178, float("inf"), float("nan"), True):
            with self.subTest(value=value), self.assertRaises(parent.Refused):
                parent.child_request(canonical_pins(), r"C:\runner-temp\owned", value)

    def test_reply_refuses_each_mandatory_verdict_damage(self):
        pins = canonical_pins()
        changes = (
            lambda r: r["packages"].pop(),
            lambda r: r["packages"].append(copy.deepcopy(r["packages"][0])),
            lambda r: r["packages"][0].update(signed=False),
            lambda r: r["packages"][0].update(valid=False),
            lambda r: r["packages"][0].update(canVerify=False),
            lambda r: r["packages"][0].update(bytes=True),
            lambda r: r["packages"][0].update(sha512="wrong"),
            lambda r: r["packages"][0].update(id="Microsoft.Other"),
            lambda r: r["packages"][0].update(version="0.0.0"),
            lambda r: r["packages"][0]["providers"].clear(),
            lambda r: r["packages"][0]["providers"].pop(),
            lambda r: r["packages"][0]["providers"].append({"kind": "other", "trust": "Valid", "errors": 0}),
            lambda r: r["packages"][0]["providers"][0].update(kind="trust"),
            lambda r: r["packages"][0]["providers"][1].update(trust="Suspect"),
            lambda r: r["packages"][0]["providers"][1].update(errors=1),
            lambda r: r["packages"][0]["providers"][1].update(errors=False),
            lambda r: r["policy"].update(allowUnknownRevocation=True),
            lambda r: r["policy"].update(revocationMode="Offline"),
            lambda r: r["policy"].update(allowUnsigned=True),
            lambda r: r["telemetry"].update(beforeConstruction=False),
            lambda r: r["telemetry"]["beforePackages"].__setitem__(1, False),
            lambda r: r["telemetry"].update(after=False),
            lambda r: r["closure"].update(complete=False),
            lambda r: r["closure"].update(scope="intent-only"),
            lambda r: r["controls"].update(unsignedRejected=False),
            lambda r: r["controls"].update(integrityMismatchRejected=False),
            lambda r: r["controls"].update(unsignedRejected=1),
            lambda r: r["controls"].update(unsignedCode="NU3008"),
            lambda r: r["controls"].update(integrityOriginalAccepted=False),
            lambda r: r["controls"].update(integrityCode="generic-error"),
            lambda r: r.update(cleanupConfirmed=False),
            lambda r: r.update(primaryErrorClass="signature_rejected"),
            lambda r: r["assemblies"].pop(),
            lambda r: r["assemblies"][0].update(sha256="0" * 64),
            lambda r: r["assemblies"][0].update(root="powershell"),
            lambda r: r["assemblies"][0].update(identity="NuGet.Common, Version=7.0.0.0, Culture=neutral"),
            lambda r: r["assemblies"][0].update(locationBound=False),
            lambda r: r["assemblies"].append(copy.deepcopy(r["assemblies"][0])),
            lambda r: r.update(rawPath=r"C:\private\must-not-be-emitted"),
        )
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                reply = complete_reply(pins)
                change(reply)
                with self.assertRaises(parent.Refused):
                    parent.read_reply(json.dumps(reply).encode(), pins)

    def test_reply_accepts_explicit_actual_public_platform_dependency(self):
        pins = canonical_pins()
        reply = complete_reply(pins)
        reply["assemblies"].append(
            {
                "name": "Newtonsoft.Json",
                "identity": "Newtonsoft.Json, Version=13.0.0.0, Culture=neutral, PublicKeyToken=30ad4fe6b2a6aeed",
                "root": "powershell",
                "file": "Newtonsoft.Json.dll",
                "sha256": "a" * 64,
                "bytes": 1234,
                "scope": "platform",
                "locationBound": True,
            }
        )
        self.assertEqual(len(parent.read_reply(json.dumps(reply).encode(), pins)["assemblies"]), 6)

    def test_reply_without_real_negative_control_proof_refuses(self):
        pins = canonical_pins()
        reply = complete_reply(pins)
        reply.pop("controls", None)
        with self.assertRaises(parent.Refused):
            parent.read_reply(json.dumps(reply).encode(), pins)

    def test_reply_refuses_cli_or_unbound_platform_dependency(self):
        pins = canonical_pins()
        for name, root in (
            ("NuGet.Commands", "sdk8"),
            ("Custom.Unreviewed", "powershell"),
            ("Newtonsoft.Json", "user"),
        ):
            reply = complete_reply(pins)
            reply["assemblies"].append(
                {
                    "name": name,
                    "identity": name + ", Version=1.0.0.0, Culture=neutral",
                    "root": root,
                    "file": name + ".dll",
                    "sha256": "a" * 64,
                    "bytes": 1234,
                    "scope": "platform",
                    "locationBound": True,
                }
            )
            with self.subTest(name=name), self.assertRaises(parent.Refused):
                parent.read_reply(json.dumps(reply).encode(), pins)

    def test_duplicate_keys_and_oversize_or_invalid_json_refuse(self):
        for raw in (b'{"schema":1,"schema":2}', b"x" * (parent.MAX_OUTPUT + 1), b"\xff", b"[]", b"NaN"):
            with self.subTest(length=len(raw)), self.assertRaises(parent.Refused):
                parent.read_reply(raw, canonical_pins())

    def test_closed_refusal_preserves_only_admitted_observations(self):
        pins = canonical_pins()
        reply = complete_reply(pins)
        reply.update(status="refused", reason="verifier_incompatible")
        with self.assertRaises(parent.Refused) as raised:
            parent.read_reply(json.dumps(reply).encode(), pins)
        self.assertEqual(
            (raised.exception.reason, set(raised.exception.observations)), ("verifier_incompatible", {"assemblies"})
        )

    def test_platform_admission_is_exact_and_local_entry_is_ineligible(self):
        env = hosted_context()
        self.assertEqual((parent.admitted(env, "win32"), parent.admitted(env, "darwin")), (True, False))

    def test_platform_admission_rejects_each_context_change(self):
        env = hosted_context()
        for field in env:
            changed = dict(env)
            changed[field] = "wrong"
            with self.subTest(field=field):
                self.assertFalse(parent.admitted(changed, "win32"))

    def test_absolute_deadline_refuses_nonfinite_or_exhausted_values(self):
        for deadline, now in ((1, 1), (1, 2), (float("nan"), 0), (float("inf"), 0), (True, 0)):
            with self.subTest(deadline=deadline), self.assertRaises(parent.Refused):
                parent.seconds_left(deadline, now)

    def test_absolute_deadline_preserves_remaining_interval(self):
        self.assertEqual(parent.seconds_left(180, 177), 3)

    def test_actual_process_wrapper_refuses_local_use_before_runtime_import(self):
        with self.assertRaises(parent.Refused) as raised:
            parent.bounded_process([sys.executable, "must-not-run"], None, Path(__file__).parent, 1, 2)
        self.assertEqual(raised.exception.reason, "platform_ineligible")

    def test_owned_retirement_never_touches_an_already_retired_process(self):
        process = FakeProcess(done=True)
        self.assertEqual((parent.retire_owned(process, 3, lambda: 0, (TimeoutError,)), process.calls), (True, []))

    def test_owned_retirement_forces_the_same_child_after_timeout(self):
        process = FakeProcess(force=True)
        self.assertEqual(
            (parent.retire_owned(process, 3, lambda: 0, (TimeoutError,)), process.calls),
            (True, ["terminate", "wait", "kill", "wait"]),
        )

    def test_unknown_retirement_never_gets_credited(self):
        process = FakeProcess(force=True, unknown=True)
        self.assertFalse(parent.retire_owned(process, 3, lambda: 0, (TimeoutError,)))

    def test_owned_graceful_retirement_is_exact(self):
        process = FakeProcess()
        self.assertEqual(
            (parent.retire_owned(process, 3, lambda: 0, (TimeoutError,)), process.calls), (True, ["terminate", "wait"])
        )

    def test_retirement_preserves_unexpected_baseexception_identity(self):
        error = BaseException("Primary sentinel")

        class RaisingProcess(FakeProcess):
            def terminate(self):
                raise error

        with self.assertRaises(BaseException) as raised:
            parent.retire_owned(RaisingProcess(), 3, lambda: 0, (TimeoutError,))
        self.assertIs(raised.exception, error)

    def test_bounded_filesystem_read_consumes_only_cap_plus_one(self):
        class ReadablePath:
            def open(self, mode):
                return io.BytesIO(b"abcd")

        with self.assertRaises(parent.Refused):
            parent.read_bounded(ReadablePath(), 3)
        self.assertEqual(parent.read_bounded(ReadablePath(), 4), b"abcd")

    def test_program_refuses_a_noncanonical_executable_name(self):
        with self.assertRaises(parent.Refused):
            parent.public_program(__file__, (Path(__file__).parent,), "git.exe")

    def test_public_capsule_contains_no_ambient_private_value_or_native_pass(self):
        value = parent.capsule({"GITHUB_SHA": r"C:\private\secret", "OPENAI_API_KEY": "secret"})
        self.assertEqual(
            (
                value["observer"],
                value["signatureVerified"],
                value["p03Verified"],
                value["nativeAcceptance"],
                "secret" in json.dumps(value),
            ),
            ("unbound", False, False, False, False),
        )

    def test_dependency_record_limit_refusals_preserve_closed_checkpoint_reason(self):
        pins = canonical_pins()
        for reason in ("dependency_initial_record_limit", "dependency_final_record_limit"):
            with self.subTest(reason=reason):
                reply = complete_reply(pins)
                reply.update(status="refused", reason=reason, primaryErrorClass=reason)
                with self.assertRaises(parent.Refused) as raised:
                    parent.read_reply(json.dumps(reply).encode(), pins)
                self.assertEqual(raised.exception.reason, reason)
                self.assertEqual(raised.exception.observations, {"assemblies": reply["assemblies"]})
                reply["status"] = "verified"
                with self.assertRaises(parent.Refused) as rejected:
                    parent.read_reply(json.dumps(reply).encode(), pins)
                self.assertEqual((rejected.exception.reason, rejected.exception.observations), ("child_failed", None))

    def test_unrecognized_dependency_limit_reason_cannot_be_reported_or_accepted(self):
        pins = canonical_pins()
        for reason in ("dependency_initial_record_limit/private", "dependency_final_record_limit_extra"):
            with self.subTest(reason=reason):
                reply = complete_reply(pins)
                reply.update(status="refused", reason=reason, primaryErrorClass=reason)
                with self.assertRaises(parent.Refused) as raised:
                    parent.read_reply(json.dumps(reply).encode(), pins)
                self.assertEqual((raised.exception.reason, raised.exception.observations), ("child_failed", None))

    def test_zz_no_application_sdk_or_runtime_attempt(self):
        self.assertEqual(_attempts, [])


class CapacityParentControls(unittest.TestCase):
    """Exercise actual consumption at independent record and wire boundaries."""

    def assert_inventory_accepted(self, count):
        pins = canonical_pins()
        raw = json.dumps(capacity_reply(pins, count), separators=(",", ":")).encode("ascii")
        self.assertLessEqual(len(raw), 65536)
        try:
            result = parent.read_reply(raw, pins)
        except parent.Refused as error:
            self.fail("Complete bounded inventory refused: " + error.reason)
        self.assertEqual(len(result["assemblies"]), count)

    def test_consumer_accepts_65_complete_public_assembly_rows(self):
        self.assert_inventory_accepted(65)

    def test_consumer_accepts_128_complete_public_assembly_rows(self):
        self.assert_inventory_accepted(128)

    def test_consumer_refuses_129_rows_even_below_byte_limit(self):
        pins = canonical_pins()
        raw = json.dumps(capacity_reply(pins, 129), separators=(",", ":")).encode("ascii")
        self.assertLessEqual(len(raw), 65536)
        with self.assertRaises(parent.Refused) as caught:
            parent.read_reply(raw, pins)
        self.assertEqual(caught.exception.reason, "dependency_unbound")

    def test_every_final_row_at_capacity_is_still_validated(self):
        pins = canonical_pins()
        changes = (
            lambda row: row.update(root="user"),
            lambda row: row.update(file="Other.dll"),
            lambda row: row.update(identity="Other, Version=1.0.0.0"),
            lambda row: row.update(sha256="not-a-hash"),
            lambda row: row.update(bytes=True),
            lambda row: row.update(bytes=0),
            lambda row: row.update(bytes=104857601),
            lambda row: row.update(scope="nuget-pinned"),
            lambda row: row.update(locationBound=False),
            lambda row: row.update(rawPath="not-public-metadata"),
            lambda row: row.update(
                name="Custom.Unreviewed", file="Custom.Unreviewed.dll", identity="Custom.Unreviewed, Version=1.0.0.0"
            ),
            lambda row: row.update(
                name="NuGet.Commands", file="NuGet.Commands.dll", identity="NuGet.Commands, Version=6.11.2.1"
            ),
        )
        for index, change in enumerate(changes):
            reply = capacity_reply(pins, 128)
            change(reply["assemblies"][-1])
            raw = json.dumps(reply, separators=(",", ":")).encode("ascii")
            self.assertLessEqual(len(raw), 65536)
            with self.subTest(index=index), self.assertRaises(parent.Refused) as caught:
                parent.read_reply(raw, pins)
            self.assertEqual(caught.exception.reason, "dependency_unbound")

    def test_duplicate_or_missing_pinned_assembly_at_capacity_refuses(self):
        pins = canonical_pins()
        duplicate = capacity_reply(pins, 128)
        duplicate["assemblies"][-1] = copy.deepcopy(duplicate["assemblies"][5])
        missing = capacity_reply(pins, 128)
        missing["assemblies"][0] = copy.deepcopy(missing["assemblies"][-1])
        missing["assemblies"][0].update(
            name="System.CapacityReplacement",
            file="System.CapacityReplacement.dll",
            identity="System.CapacityReplacement, Version=1.0.0.0, Culture=neutral",
        )
        for label, reply in (("duplicate", duplicate), ("missing-pinned", missing)):
            raw = json.dumps(reply, separators=(",", ":")).encode("ascii")
            self.assertLessEqual(len(raw), 65536)
            with self.subTest(case=label), self.assertRaises(parent.Refused):
                parent.read_reply(raw, pins)

    def test_capacity_does_not_bypass_mandatory_verification_proof(self):
        pins = canonical_pins()
        changes = (
            lambda reply: reply["policy"].update(allowUnsigned=True),
            lambda reply: reply["policy"].update(revocationMode="Offline"),
            lambda reply: reply["telemetry"].update(after=False),
            lambda reply: reply["controls"].update(unsignedRejected=False),
            lambda reply: reply["controls"].update(integrityMismatchRejected=False),
            lambda reply: reply["packages"][0].update(signed=False),
            lambda reply: reply["packages"][0].update(valid=False),
            lambda reply: reply["packages"][0]["providers"][1].update(trust="Suspect"),
            lambda reply: reply["closure"].update(complete=False),
            lambda reply: reply["closure"].update(unloadedReferences=513),
            lambda reply: reply.update(cleanupConfirmed=False),
            lambda reply: reply["assemblies"][0].update(sha256="0" * 64),
        )
        for index, change in enumerate(changes):
            reply = capacity_reply(pins, 128)
            change(reply)
            raw = json.dumps(reply, separators=(",", ":")).encode("ascii")
            self.assertLessEqual(len(raw), 65536)
            with self.subTest(index=index), self.assertRaises(parent.Refused):
                parent.read_reply(raw, pins)

    def test_exact_output_byte_limit_remains_accepted(self):
        pins = canonical_pins()
        raw = json.dumps(complete_reply(pins), separators=(",", ":")).encode("ascii")
        raw += b" " * (65536 - len(raw))
        self.assertEqual(len(raw), 65536)
        self.assertEqual(parent.read_reply(raw, pins)["status"], "verified")

    def test_one_byte_over_output_limit_still_refuses(self):
        pins = canonical_pins()
        raw = json.dumps(complete_reply(pins), separators=(",", ":")).encode("ascii")
        raw += b" " * (65537 - len(raw))
        self.assertEqual(len(raw), 65537)
        with self.assertRaises(parent.Refused) as caught:
            parent.read_reply(raw, pins)
        self.assertEqual(caught.exception.reason, "capture_overflow")

    def test_maximal_128_row_metadata_still_refuses_output_overflow(self):
        pins = canonical_pins()
        reply = capacity_reply(pins, 128, maximal=True)
        self.assertEqual(parent.assembly_rows(reply["assemblies"]), set(parent.NUGET_HASHES))
        raw = json.dumps(reply, separators=(",", ":")).encode("ascii")
        self.assertGreater(len(raw), 65536)
        with self.assertRaises(parent.Refused) as caught:
            parent.read_reply(raw, pins)
        self.assertEqual(caught.exception.reason, "capture_overflow")

    def test_source_contract_pairs_producer_and_consumer_boundary(self):
        script = (
            Path(__file__).with_name("windows_package_signature_prerequisite_task155.ps1").read_text(encoding="utf-8")
        )
        guards = re.findall(r"(?m)^\s*if \(\$script:assemblyRows\.Count -ge ([0-9]+)\) \{$", script)
        self.assertEqual([int(value) for value in guards], [128])


class FakeProcess:
    """A protocol endpoint for actual retirement logic; never a real process."""

    def __init__(self, *, done=False, force=False, unknown=False):
        self.done, self.force, self.unknown = done, force, unknown
        self.calls = []

    def poll(self):
        return 0 if self.done else None

    def terminate(self):
        self.calls.append("terminate")
        if not self.force:
            self.done = True

    def kill(self):
        self.calls.append("kill")
        if not self.unknown:
            self.done = True

    def wait(self, *, timeout):
        self.calls.append("wait")
        if not self.done:
            raise TimeoutError("Owned endpoint incomplete")
        return 0


class MainBoundaryCase:
    """Actual-main lifecycle model; no fake NuGet/SDK or actual OS dispatch."""

    def __init__(self, scenario):
        self.scenario = scenario
        self.environment = hosted_context() | {
            "PROGRAMFILES": r"C:\Program Files",
            "PROGRAMDATA": r"C:\ProgramData",
            "RUNNER_TOOL_CACHE": r"C:\hostedtoolcache",
        }
        self.tooling = r"D:\a\_temp\task155-public-owned"
        if scenario == "invalid_request":
            self.tooling += "a" * 240
        self.created_identity = (7, 11)
        self.current_identity = self.created_identity
        self.removed = []
        self.dispatch_calls = []
        self.clock_calls = 0
        self.report = None
        self.stdout = io.StringIO()
        self.pin_source = Path(__file__).with_name("windows_anchored_contract_probe_task155.py").read_bytes()
        self.pins = parent.pins_from_source(self.pin_source)
        self.source_data = b"fixed modeled observer source data"
        digest = parent.hashlib.sha256(self.source_data).hexdigest()
        self.source_hashes = dict.fromkeys(parent.SOURCE_PATHS, digest)

    def now(self):
        self.clock_calls += 1
        return 0 if self.clock_calls == 1 else (175 if self.scenario == "deadline" else 1)

    def path(self, value):
        return BoundaryPath(self, str(value))

    def read(self, path, cap):
        return self.pin_source if str(path).replace("\\", "/").endswith(parent.PIN_PATH) else self.source_data

    def remove(self, path):
        self.removed.append(str(path))

    def capture(self, arguments, payload, cwd, work_deadline, retirement_deadline, **kwargs):
        self.dispatch_calls.append(tuple(arguments))
        if self.scenario == "dispatch_exception":
            raise RuntimeError("Modeled uncaptured dispatch failure")
        if self.scenario == "identity_replaced":
            self.current_identity = (7, 99)
        reply = complete_reply(self.pins)
        code = 0
        if self.scenario == "retired_refusal":
            reply.update(status="refused", reason="signature_rejected", primaryErrorClass="signature_rejected")
            code = 2
        retired = {"live": False, "unknown": None, "truthy_unknown": "retired", "numeric_unknown": 1}.get(
            self.scenario, True
        )
        return {
            "started": True,
            "retired": retired,
            "timeout": False,
            "overflow": False,
            "ioFailed": False,
            "stderrBytes": 0,
            "cancelled": False,
            "code": code,
            "stdout": json.dumps(reply).encode(),
        }

    def run(self):
        """Patch only explicit parent/stdlib boundaries and restore every binding."""
        original_request = parent.child_request

        def request(*args):
            if self.scenario == "cancel_request":
                raise KeyboardInterrupt
            return original_request(*args)

        changes = (
            (parent, "Path", self.path),
            (parent, "sys", SimpleNamespace(platform="win32")),
            (parent, "time", SimpleNamespace(monotonic=self.now)),
            (parent, "public_program", lambda value, roots, name: value),
            (parent, "source_bindings", lambda *args: (self.source_hashes, self.pins)),
            (parent, "read_bounded", self.read),
            (parent, "bounded_process", self.capture),
            (parent, "child_request", request),
            (shutil, "which", lambda name: r"C:\Program Files\Git\cmd\git.exe"),
            (shutil, "rmtree", self.remove),
            (tempfile, "mkdtemp", lambda **kwargs: self.tooling),
            (os, "environ", self.environment),
            (sys, "stdout", self.stdout),
        )
        saved = []
        try:
            for target, key, value in changes:
                saved.append((target, key, getattr(target, key)))
                setattr(target, key, value)
            result = parent.main()
        finally:
            for target, key, value in reversed(saved):
                setattr(target, key, value)
        return result, json.loads(self.report)


class BoundaryPath:
    """In-memory path observations and output; never creates/deletes a real path."""

    def __init__(self, case, value):
        self.case, self.value = case, value

    def __str__(self):
        return self.value

    def __truediv__(self, value):
        return BoundaryPath(self.case, parent.ntpath.join(self.value, str(value)))

    @property
    def parent(self):
        return BoundaryPath(self.case, parent.ntpath.dirname(self.value))

    def is_absolute(self):
        return parent.ntpath.isabs(self.value)

    def is_dir(self):
        return True

    def stat(self):
        if self.value == self.case.tooling and self.case.scenario == "identity_unknown":
            raise OSError("Modeled unknown initial identity")
        return SimpleNamespace(st_dev=self.case.current_identity[0], st_ino=self.case.current_identity[1])

    def is_symlink(self):
        return self.value == self.case.tooling and self.case.scenario == "symlink"

    def lstat(self):
        return SimpleNamespace(
            st_file_attributes=0x400 if self.value == self.case.tooling and self.case.scenario == "reparse" else 0
        )

    def exists(self):
        return self.value not in self.case.removed

    def mkdir(self, **kwargs):
        return None

    def open(self, mode):
        case = self.case

        class Writer(io.BytesIO):
            def close(self):
                if not self.closed:
                    case.report = self.getvalue()
                super().close()

        return Writer()


class SignatureMainLifecycleControls(unittest.TestCase):
    """Actual-main boundary controls; no Windows, NuGet or process proof."""

    def test_pre_dispatch_deadline_cleans_known_scratch_and_preserves_timeout(self):
        case = MainBoundaryCase("deadline")
        result, receipt = case.run()
        self.assertEqual(
            (
                result,
                receipt["reason"],
                receipt["primaryErrorClass"],
                receipt["cleanupConfirmed"],
                case.removed,
                case.dispatch_calls,
            ),
            (2, "timeout", "timeout", True, [case.tooling], []),
        )

    def test_pre_dispatch_invalid_request_cleans_known_scratch_and_preserves_refusal(self):
        case = MainBoundaryCase("invalid_request")
        result, receipt = case.run()
        self.assertEqual(
            (
                result,
                receipt["reason"],
                receipt["primaryErrorClass"],
                receipt["cleanupConfirmed"],
                case.removed,
                case.dispatch_calls,
            ),
            (2, "source_mismatch", "source_mismatch", True, [case.tooling], []),
        )

    def test_modeled_success_cleans_after_explicit_retirement(self):
        case = MainBoundaryCase("success")
        result, receipt = case.run()
        self.assertEqual(
            (
                result,
                receipt["completed"],
                receipt["cleanupConfirmed"],
                receipt["childRetired"],
                receipt["verifierDispatchAttempted"],
                case.removed,
            ),
            (0, True, True, True, True, [case.tooling]),
        )

    def test_returned_retired_refusal_preserves_primary_reason_and_cleans(self):
        case = MainBoundaryCase("retired_refusal")
        result, receipt = case.run()
        self.assertEqual(
            (result, receipt["reason"], receipt["primaryErrorClass"], receipt["cleanupConfirmed"], case.removed),
            (2, "signature_rejected", "signature_rejected", True, [case.tooling]),
        )

    def test_live_unknown_or_truthy_retirement_never_authorizes_deletion(self):
        for scenario in ("live", "unknown", "truthy_unknown", "numeric_unknown"):
            with self.subTest(scenario=scenario):
                case = MainBoundaryCase(scenario)
                result, receipt = case.run()
                self.assertEqual(
                    (result, receipt["completed"], receipt["childRetired"], receipt["cleanupConfirmed"], case.removed),
                    (2, False, False, False, []),
                )

    def test_exception_after_dispatch_is_unknown_not_absence_of_a_child(self):
        case = MainBoundaryCase("dispatch_exception")
        result, receipt = case.run()
        self.assertEqual(
            (
                result,
                receipt["verifierDispatchAttempted"],
                receipt["verifierInvocations"],
                receipt["cleanupConfirmed"],
                receipt["primaryErrorClass"],
                case.removed,
            ),
            (2, True, None, False, "internal_error", []),
        )

    def test_unknown_initial_scratch_identity_is_never_deleted(self):
        case = MainBoundaryCase("identity_unknown")
        result, receipt = case.run()
        self.assertEqual(
            (
                result,
                receipt["verifierDispatchAttempted"],
                receipt["cleanupConfirmed"],
                case.dispatch_calls,
                case.removed,
            ),
            (2, False, False, [], []),
        )

    def test_replaced_scratch_identity_is_never_deleted(self):
        case = MainBoundaryCase("identity_replaced")
        result, receipt = case.run()
        self.assertEqual(
            (result, receipt["reason"], receipt["cleanupConfirmed"], case.removed), (2, "cleanup_failed", False, [])
        )

    def test_symlink_or_reparse_scratch_is_never_deleted(self):
        for scenario in ("symlink", "reparse"):
            with self.subTest(scenario=scenario):
                case = MainBoundaryCase(scenario)
                result, receipt = case.run()
                self.assertEqual(
                    (result, receipt["reason"], receipt["cleanupConfirmed"], case.removed),
                    (2, "cleanup_failed", False, []),
                )

    def test_pre_dispatch_cancellation_preserves_reason_after_known_cleanup(self):
        case = MainBoundaryCase("cancel_request")
        result, receipt = case.run()
        self.assertEqual(
            (
                result,
                receipt["reason"],
                receipt["primaryErrorClass"],
                receipt["cleanupConfirmed"],
                receipt["verifierDispatchAttempted"],
                case.removed,
            ),
            (130, "cancelled", "cancelled", True, False, [case.tooling]),
        )

    def test_modeled_boundaries_restore_all_original_bindings(self):
        targets = (
            (parent, "Path"),
            (parent, "sys"),
            (parent, "time"),
            (parent, "public_program"),
            (parent, "source_bindings"),
            (parent, "read_bounded"),
            (parent, "bounded_process"),
            (parent, "child_request"),
            (shutil, "which"),
            (shutil, "rmtree"),
            (tempfile, "mkdtemp"),
            (os, "environ"),
            (sys, "stdout"),
        )
        original = [getattr(target, key) for target, key in targets]
        MainBoundaryCase("deadline").run()
        self.assertTrue(
            all(getattr(target, key) is expected for (target, key), expected in zip(targets, original, strict=True))
        )


if __name__ == "__main__":
    try:
        program = unittest.main(verbosity=2, exit=False)
    finally:
        builtins.__import__ = _original_import
        _guard_active = False
    print(
        json.dumps(
            {"runtimeGuardAttempts": len(_attempts), "importHookRestored": builtins.__import__ is _original_import}
        )
    )
    raise SystemExit(0 if program.result.wasSuccessful() and not _attempts else 1)
