"""Guarded stdlib protocol/data controls; never a compiler or signature run."""

import _thread
import builtins
import contextlib
import gc
import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace


class ForbiddenOperation(BaseException):
    """A forbidden local start is fatal, never a skipped control."""


_original_import = builtins.__import__
_attempts = []
_direct = __name__ == "__main__"
_guard_active = _direct
_saved_startups = []


def guarded_import(name, *args, **kwargs):
    """Permit only stdlib while loading and testing the actual Python parent."""
    level = kwargs.get("level", args[3] if len(args) > 3 else 0)
    namespace = args[0] if args else kwargs.get("globals")
    root = ((namespace or {}).get("__package__", "") if level else name).partition(".")[0]
    if root not in sys.stdlib_module_names | {"__main__"} or root in {
        "socket",
        "ssl",
        "ctypes",
        "subprocess",
        "threading",
        "multiprocessing",
        "asyncio",
    }:
        _attempts.append("import:" + name)
        raise ForbiddenOperation("Forbidden import")
    return _original_import(name, *args, **kwargs)


def refuse_start(event, _arguments):
    """Block runtime starts even through a previously imported module."""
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


def refuse_local_start(*args, **kwargs):
    """Also guard preloaded thread/signal/explicit-GC entry points."""
    _attempts.append("local-start")
    raise ForbiddenOperation("Forbidden local start")


if _direct:
    builtins.__import__ = guarded_import
    sys.addaudithook(refuse_start)
    startup_targets = [(_thread, "start_new_thread"), (gc, "collect"), (signal, "signal"), (signal, "raise_signal")]
    if "threading" in sys.modules:
        startup_targets.append((sys.modules["threading"].Thread, "start"))
    for target, name in startup_targets:
        _saved_startups.append((target, name, getattr(target, name)))
        setattr(target, name, refuse_local_start)
_spec = importlib.util.spec_from_file_location(
    "task155_header_parent", Path(__file__).with_name("windows_header_compile_prerequisite_task155.py")
)
parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent)
_data_root = Path(os.environ.get("TASK155_PIN_ROOT", str(Path(__file__).resolve().parents[2])))


def archive_bytes(entries):
    """Create tiny ordinary ZIP data, never a target package or executable."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries:
            member = zipfile.ZipInfo(name)
            # Preserve deliberately unsafe test data before the real reader
            # applies its platform filename normalization.
            member.filename = member.orig_filename
            member.compress_type = archive.compression
            archive.writestr(member, value)
    return output.getvalue()


def small_pin(value):
    import base64

    return {"bytes": len(value), "sha512": base64.b64encode(hashlib.sha512(value).digest()).decode("ascii")}


def capture(stdout=b"", *, code=0):
    return {
        "code": code,
        "started": True,
        "stdout": stdout,
        "stderrBytes": 0,
        "retired": True,
        "overflow": False,
        "ioFailed": False,
        "timeout": False,
        "cancelled": False,
    }


def command_fixture():
    compiler = r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.44\bin\Hostx64\x64\cl.exe"
    abi = r"D:\native-pins\Helper_Scripts\ci\windows_anchored_contract_probe_task155_abi.cpp"
    roots = (
        r"C:\msvc\include",
        r"D:\public\headers\sdk\c\Include\10.0.28000.0\um",
        r"D:\public\headers\wdk\c\Include\10.0.28000.0\km",
    )
    return compiler, abi, roots, r"D:\public"


class TestInitialContracts(unittest.TestCase):
    """Feature REDs require real parent/data/command behavior, not missing imports."""

    def test_archive_snapshot_returns_exact_hash_bound_immutable_bytes(self):
        value = archive_bytes([("c/Include/10.0.28000.0/um/Windows.h", b"owned header\n")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.nupkg"
            path.write_bytes(value)
            self.assertEqual(parent.archive_snapshot(path, small_pin(value), parent.time.monotonic() + 10), value)

    def test_header_extraction_writes_only_selected_header_data(self):
        value = archive_bytes(
            [
                ("c/Include/10.0.28000.0/um/Windows.h", b"owned header\n"),
                ("tools/never.exe", b"data only; must not extract"),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            inventory = {}
            root = Path(directory)
            parent.extract_headers(value, "sdk", root, inventory, parent.time.monotonic() + 10)
            expected = root / "sdk/c/Include/10.0.28000.0/um/Windows.h"
            self.assertTrue(expected.is_file())
            self.assertEqual(expected.read_bytes(), b"owned header\n")
            self.assertFalse((root / "sdk/tools/never.exe").exists())

    def test_builder_has_both_translation_units_and_only_offset_difference(self):
        result = parent.compiler_inputs(*command_fixture())
        commands = result.get("commands", [])
        self.assertEqual(len(commands), 2)
        self.assertEqual(
            [(left, right) for left, right in zip(*commands, strict=True) if left != right],
            [("/DTASK155_EXPECT_NAME_OFFSET=20", "/DTASK155_EXPECT_NAME_OFFSET=21")],
        )
        for command in commands:
            self.assertEqual(command[-2:], [r"D:\public\task155_public.cpp", r"D:\public\task155_nt.cpp"])

    def test_wrapper_bytes_separate_public_and_nt_macros(self):
        actual = parent.compiler_inputs(*command_fixture())["wrappers"]
        include = '#include "D:/native-pins/Helper_Scripts/ci/windows_anchored_contract_probe_task155_abi.cpp"\n'
        self.assertEqual(
            actual,
            {
                "task155_public.cpp": "#define TASK155_PUBLIC 1\n" + include,
                "task155_nt.cpp": "#define TASK155_PUBLIC 0\n" + include,
            },
        )

    def test_actual_consumer_accepts_bound_trace_without_wrapper_banners(self):
        inputs = parent.compiler_inputs(*command_fixture())
        abi = command_fixture()[1]
        windows = command_fixture()[2][1] + r"\Windows.h"
        ntifs = command_fixture()[2][2] + r"\ntifs.h"
        traces = "".join(f"Note: including file:   {path}\n" for path in (abi, windows, abi, ntifs)).encode()
        bindings = {
            "inputs": inputs,
            "compiler": command_fixture()[0],
            "abi": abi,
            "includeRoots": command_fixture()[2],
            "tooling": command_fixture()[3],
            "tracePaths": {abi: "abi", windows: "sdk:um:Windows.h", ntifs: "wdk:km:ntifs.h"},
        }
        commands = inputs.get("commands", [[], []])
        positive = {"arguments": commands[0], "capture": capture(traces)}
        negative = {
            "arguments": commands[1],
            "capture": capture(traces + b"error C2338: TASK155_LINK_NAME_OFFSET\n", code=2),
        }
        self.assertTrue(parent.compiler_proof(positive, negative, bindings).get("qualified", False))


def canonical_pins():
    """Use the existing hash-bound two-literal data parser, not the held module."""
    return parent.signature.pins_from_source(
        parent.signature.read_bounded(_data_root / parent.signature.PIN_PATH, 262144)
    )


def complete_reply(pins):
    """Complete serialized consumer fixture; no installed SDK is fabricated."""
    managed = parent.signature
    return {
        "schema": "task155-managed-signatures-v1",
        "status": "verified",
        "reason": "none",
        "cleanupConfirmed": True,
        "primaryErrorClass": "none",
        "platform": {"powershell": "7.6.10", "dotnet": "10.0.0", "windows": "10.0.26100.0"},
        "policy": dict(managed.POLICY),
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
            for name, digest in managed.NUGET_HASHES.items()
        ],
        "closure": {"complete": True, "unloadedReferences": 0, "scope": "loaded-before-and-after-verification"},
        "controls": dict(managed.CONTROL_FACTS),
        "packages": [
            {
                **{key: pin[key] for key in ("label", "id", "version", "bytes", "sha512")},
                "canVerify": True,
                "signed": True,
                "valid": True,
                "providers": [{"kind": kind, "trust": "Valid", "errors": 0} for kind in ("integrity", "trust")],
            }
            for pin in pins
        ],
    }


@contextlib.contextmanager
def changed(bindings):
    """Restore exact source/stdlib protocol bindings even after BaseException."""
    saved = [(target, name, getattr(target, name)) for target, name, _value in bindings]
    try:
        for target, name, value in bindings:
            setattr(target, name, value)
        yield
    finally:
        for target, name, value in reversed(saved):
            setattr(target, name, value)


class MainCase:
    """Actual main with explicit source/discovery/process/time protocol seams."""

    def __init__(self, root, scenario="complete"):
        self.root, self.scenario = root, scenario
        self.calls, self.phases, self.removed, self.created = [], [], [], []
        self.clock_calls = 0
        self.clock_value = 1
        self.tooling_symlink = False
        self.pins = canonical_pins()
        self.context = {
            "pins": self.pins,
            "observer": root,
            "native": root,
            "runnerTemp": root,
            "pwsh": r"C:\Program Files\PowerShell\7\pwsh.exe",
            "sourceHashes": {},
            "toolHashes": {},
            "abi": command_fixture()[1],
        }
        self.environment = {
            "GITHUB_ACTIONS": "true",
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_REF": parent.signature.BRANCH,
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_SHA": "a" * 40,
            "TASK155_OBSERVER": r"D:\observer",
            "TASK155_PIN_ROOT": r"D:\native-pins",
            "TASK155_PWSH": self.context["pwsh"],
            "RUNNER_TEMP": r"D:\runner-temp",
            "TASK155_HEADER_COMPILE": "1",
            "GITHUB_JOB": "header-compile-prerequisite",
            "RUNNER_ARCH": "X64",
            "GITHUB_WORKFLOW_REF": "rmusser01/tldw_server/.github/workflows/windows-header-compile-prerequisite-task155.yml@"
            + parent.signature.BRANCH,
        }
        self.bindings = None

    def now(self):
        self.clock_calls += 1
        return 0 if self.clock_calls == 1 else (175 if self.scenario == "expired" else self.clock_value)

    def prepare(self, context, tooling, deadline):
        self.phases.append("prepare")
        compiler, abi, roots, output = command_fixture()
        inputs = parent.compiler_inputs(compiler, abi, roots, output)
        paths = {abi: "abi", roots[1] + r"\Windows.h": "sdk:um:Windows.h", roots[2] + r"\ntifs.h": "wdk:km:ntifs.h"}
        for name, text in inputs["wrappers"].items():
            (tooling / name).write_bytes(text.encode("ascii"))
        self.bindings = {
            "inputs": inputs,
            "compiler": compiler,
            "abi": abi,
            "includeRoots": roots,
            "tooling": output,
            "tracePaths": paths,
            "compilerHash": "b" * 64,
            "headerDigest": "c" * 64,
            "headerCount": 3,
            "wrapperHashes": {
                name: hashlib.sha256(text.encode()).hexdigest() for name, text in inputs["wrappers"].items()
            },
            "environment": {"VSLANG": "1033"},
            "toolsetDeclaration": {"version": "14.44", "sha256": "d" * 64},
        }
        return self.bindings

    def dispatch(self, arguments, payload, cwd, work, retirement, **kwargs):
        self.calls.append((list(arguments), payload, work, retirement, kwargs))
        if self.scenario == "escaping":
            raise RuntimeError("owned uncaptured helper exception")
        if len(self.calls) == 1:
            self.phases.append("signature")
            reply = complete_reply(self.pins)
            if self.scenario == "partial":
                del reply["controls"]
            if self.scenario == "permissive":
                reply["policy"]["allowUnknownRevocation"] = True
            if self.scenario == "invalid_provider":
                reply["packages"][0]["providers"][0]["trust"] = "Invalid"
            result = capture(json.dumps(reply).encode())
            if self.scenario == "live":
                result["retired"] = False
            if self.scenario == "truthy":
                result["retired"] = 1
            if self.scenario == "unknown":
                result["retired"] = None
            if self.scenario == "truthy_text":
                result["retired"] = "retired"
            if self.scenario == "missing_retirement":
                del result["retired"]
            if self.scenario == "failed_spawn":
                result.update(started=False, code=None, ioFailed=True)
            if self.scenario == "reader_failure":
                result["ioFailed"] = True
            if self.scenario == "cancelled":
                result["cancelled"] = True
            if self.scenario == "timeout":
                result["timeout"] = True
            if self.scenario == "replaced":
                Path(cwd).rename(self.root / "displaced-owned-tree")
                Path(cwd).mkdir()
            if self.scenario == "symlink":
                self.tooling_symlink = True
            return result
        self.phases.append("compiler")
        index = len(self.calls) - 2
        self.assert_command(index, arguments)
        paths = self.bindings["tracePaths"]
        abi = self.bindings["abi"]
        trace = "".join(
            f"Note: including file: {path}\n" for path in (abi, *[p for p in paths if p != abi], abi)
        ).encode()
        code = 2 if index else 0
        if self.scenario == "negative_proof_rejected" and index == 1:
            code = 0
        if self.scenario == "positive_proof_rejected" and index == 0:
            code = 7
        return capture(trace + (b"error C2338: TASK155_LINK_NAME_OFFSET\n" if index == 1 else b""), code=code)

    def assert_command(self, index, arguments):
        if index not in (0, 1) or arguments != self.bindings["inputs"]["commands"][index]:
            raise AssertionError("unexpected compiler dispatch")

    def run(self):
        import shutil

        real_create, real_remove = tempfile.mkdtemp, shutil.rmtree
        request = parent.signature.child_request
        original_identity = parent._identity

        def identity(path):
            if self.tooling_symlink and str(path) in self.created:
                import stat

                class LinkObservation:
                    def lstat(self):
                        return SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0)

                return original_identity(LinkObservation())
            return original_identity(path)

        def create(**kwargs):
            value = real_create(**kwargs)
            self.created.append(value)
            return value

        def remove(path):
            self.removed.append(str(path))
            if self.scenario == "cleanup_failure":
                raise OSError("owned cleanup refusal")
            result = real_remove(path)
            if self.scenario == "cleanup_late":
                self.clock_value = 181
            return result

        def recheck(*args):
            self.phases.append("recheck")
            if self.scenario == "changed":
                raise parent.Refused("input_changed")

        output = io.StringIO()
        with changed(
            (
                (parent, "sys", SimpleNamespace(platform="win32", maxsize=2**63 - 1, version_info=(3, 12, 13))),
                (parent, "time", SimpleNamespace(monotonic=self.now)),
                (parent, "source_context", lambda *args: self.context),
                (parent, "prepare_inputs", self.prepare),
                (parent, "recheck_inputs", recheck),
                (parent, "_identity", identity),
                (parent.signature, "bounded_process", self.dispatch),
                (
                    parent.signature,
                    "child_request",
                    lambda pins, tooling, seconds: request(pins, r"D:\public", seconds),
                ),
                (tempfile, "mkdtemp", create),
                (shutil, "rmtree", remove),
                (os, "environ", self.environment),
            )
        ):
            with contextlib.redirect_stdout(output):
                code = parent.main()
        report = self.root / "task155-header-compile-report/capsule.json"
        receipt = (
            json.loads(report.read_bytes()) if report.is_file() else json.loads(output.getvalue().splitlines()[-1])
        )
        return code, receipt


class TestMainContracts(unittest.TestCase):
    """Parent/signature/lifetime contracts under explicit inert boundary delegates."""

    def test_proof_refusal_retains_both_validated_integer_exit_codes(self):
        for scenario, expected in (("negative_proof_rejected", (0, 0)), ("positive_proof_rejected", (7, 2))):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                case = MainCase(Path(directory), scenario)
                code, receipt = case.run()
                self.assertEqual(
                    (code, receipt["reason"], receipt["abiSubgateQualified"]), (2, "compiler_rejected", False)
                )
                self.assertEqual((receipt["positiveCode"], receipt["negativeCode"]), expected)
                self.assertTrue(receipt["cleanupConfirmed"])
                self.assertEqual(len(case.calls), 3)

    def test_complete_protocol_qualifies_only_subgate_after_retirement_and_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory))
            code, receipt = case.run()
            self.assertEqual(
                (code, receipt.get("abiSubgateQualified"), receipt.get("cleanupConfirmed")), (0, True, True)
            )
            self.assertEqual(case.phases, ["signature", "prepare", "compiler", "compiler", "recheck"])
            self.assertEqual(len(case.removed), 1)

    def test_partial_signature_never_prepares_headers_or_dispatches_compiler(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory), "partial")
            code, receipt = case.run()
            self.assertEqual((code, receipt.get("abiSubgateQualified")), (2, False))
            self.assertEqual(case.phases, ["signature"])
            self.assertEqual(len(case.removed), 1)

    def test_permissive_or_invalid_proof_never_prepares_headers_or_compiler(self):
        for scenario in ("permissive", "invalid_provider"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                case = MainCase(Path(directory), scenario)
                code, receipt = case.run()
                self.assertEqual((code, receipt["abiSubgateQualified"], case.phases), (2, False, ["signature"]))
                self.assertEqual(len(case.removed), 1)

    def test_pre_dispatch_expiry_cleans_known_empty_scratch_preserving_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory), "expired")
            code, receipt = case.run()
            self.assertEqual(
                (code, receipt.get("primaryErrorClass"), receipt.get("cleanupConfirmed")), (2, "timeout", True)
            )
            self.assertEqual((len(case.created), len(case.removed), len(case.calls)), (1, 1, 0))

    def test_uncaptured_dispatch_exception_never_authorizes_tooling_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory), "escaping")
            code, receipt = case.run()
            self.assertEqual(
                (code, receipt.get("abiSubgateQualified"), receipt.get("cleanupConfirmed")), (2, False, False)
            )
            self.assertEqual((len(case.created), len(case.calls), len(case.removed)), (1, 1, 0))


def proof_records():
    compiler, abi, roots, tooling = command_fixture()
    inputs = parent.compiler_inputs(compiler, abi, roots, tooling)
    paths = {abi: "abi", roots[1] + r"\Windows.h": "sdk:um:Windows.h", roots[2] + r"\ntifs.h": "wdk:km:ntifs.h"}
    traces = "".join(
        f"Note: including file:   {path}\n" for path in (abi, *[p for p in paths if p != abi], abi)
    ).encode()
    bindings = {
        "inputs": inputs,
        "compiler": compiler,
        "abi": abi,
        "includeRoots": roots,
        "tooling": tooling,
        "tracePaths": paths,
    }
    return (
        {"arguments": inputs["commands"][0], "capture": capture(traces)},
        {
            "arguments": inputs["commands"][1],
            "capture": capture(traces + b"error C2338: TASK155_LINK_NAME_OFFSET\n", code=2),
        },
        bindings,
    )


class TestConsumerRefusals(unittest.TestCase):
    """A marker alone is neither a compiler diagnostic nor a complete proof."""

    def test_marker_in_unrelated_or_additional_diagnostic_does_not_qualify(self):
        for diagnostic in (
            b"error C1000: TASK155_LINK_NAME_OFFSET\n",
            b"error C2338: TASK155_LINK_NAME_OFFSET\nerror C1083: unavailable header\n",
        ):
            with self.subTest(diagnostic=diagnostic):
                positive, negative, bindings = proof_records()
                negative["capture"]["stdout"] = positive["capture"]["stdout"] + diagnostic
                with self.assertRaises(parent.Refused):
                    parent.compiler_proof(positive, negative, bindings)

    def test_signal_or_windows_exception_exit_is_not_static_assert_failure(self):
        for code in (-1, 0xC0000005):
            with self.subTest(code=code):
                positive, negative, bindings = proof_records()
                negative["capture"]["code"] = code
                with self.assertRaises(parent.Refused):
                    parent.compiler_proof(positive, negative, bindings)

    def test_malformed_or_extra_capture_fields_never_qualify(self):
        variants = (
            ("extra", True),
            ("retired", 1),
            ("retired", None),
            ("started", 1),
            ("code", False),
            ("stderrBytes", False),
            ("overflow", 0),
        )
        for key, value in variants:
            with self.subTest(key=key, value=value):
                positive, negative, bindings = proof_records()
                negative["capture"][key] = value
                with self.assertRaises(parent.Refused):
                    parent.compiler_proof(positive, negative, bindings)

    def test_missing_partial_or_unequal_include_evidence_never_qualifies(self):
        for mutation in (
            "empty",
            "cpp-once",
            "declaring-missing",
            "unequal",
            "localized",
            "stderr",
            "outside",
            "marker-only-stderr",
        ):
            with self.subTest(mutation=mutation):
                positive, negative, bindings = proof_records()
                raw = negative["capture"]["stdout"]
                if mutation == "empty":
                    positive["capture"]["stdout"] = b""
                elif mutation == "cpp-once":
                    row = f'Note: including file:   {bindings["abi"]}\n'.encode()
                    negative["capture"]["stdout"] = raw.replace(row, b"", 1)
                elif mutation == "declaring-missing":
                    negative["capture"]["stdout"] = b"\n".join(row for row in raw.splitlines() if b"ntifs.h" not in row)
                elif mutation == "unequal":
                    negative["capture"]["stdout"] = raw + f'Note: including file:   {bindings["abi"]}\n'.encode()
                elif mutation == "localized":
                    negative["capture"]["stdout"] = raw.replace(b"Note: including file:", b"Remarque: fichier inclus:")
                elif mutation == "stderr":
                    negative["capture"]["stderrBytes"] = 1
                elif mutation == "outside":
                    negative["capture"]["stdout"] = raw + b"Note: including file: C:\\outside\\unknown.h\n"
                else:
                    negative["capture"]["stdout"] = raw.replace(b"TASK155_LINK_NAME_OFFSET", b"other assertion")
                    negative["capture"]["stderrBytes"] = 27
                with self.assertRaises(parent.Refused):
                    parent.compiler_proof(positive, negative, bindings)


class TestLifetimeRefusals(unittest.TestCase):
    """Actual main ownership controls; every process endpoint remains inert."""

    def test_cleanup_overrun_remains_timeout_and_never_qualifies(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory), "cleanup_late")
            code, receipt = case.run()
            self.assertEqual((code, receipt["reason"], receipt["abiSubgateQualified"]), (2, "timeout", False))

    def test_live_or_truthy_retirement_never_authorizes_deletion(self):
        for scenario in ("live", "truthy", "unknown", "truthy_text", "missing_retirement"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                case = MainCase(Path(directory), scenario)
                code, receipt = case.run()
                self.assertEqual((code, receipt["cleanupConfirmed"], case.removed), (2, False, []))
                self.assertFalse(receipt["registeredRuntimeChildrenRetired"])

    def test_failed_spawn_reader_failure_and_cancelled_reply_preserve_primary(self):
        for scenario, reason, code in (
            ("failed_spawn", "child_failed", 2),
            ("reader_failure", "child_failed", 2),
            ("cancelled", "cancelled", 130),
            ("timeout", "timeout", 2),
        ):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                case = MainCase(Path(directory), scenario)
                actual, receipt = case.run()
                self.assertEqual(
                    (actual, receipt["primaryErrorClass"], receipt["cleanupConfirmed"]), (code, reason, True)
                )
                self.assertFalse(receipt["abiSubgateQualified"])
                self.assertEqual(len(case.removed), 1)

    def test_changed_initial_identity_does_not_delete_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory), "replaced")
            code, receipt = case.run()
            self.assertEqual((code, receipt["cleanupConfirmed"], case.removed), (2, False, []))
            self.assertFalse(receipt["abiSubgateQualified"])

    def test_replaced_or_symlink_tooling_refuses_before_header_preparation(self):
        for scenario in ("replaced", "symlink"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                case = MainCase(Path(directory), scenario)
                code, receipt = case.run()
                self.assertEqual((code, receipt["abiSubgateQualified"], case.removed), (2, False, []))
                self.assertEqual(case.phases, ["signature"])

    def test_unknown_initial_identity_refuses_without_dispatch_or_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory))

            def unknown(path):
                raise OSError("owned identity unavailable")

            with changed(((parent, "_identity", unknown),)):
                code, receipt = case.run()
            self.assertEqual((code, receipt["cleanupConfirmed"], case.calls, case.removed), (2, False, [], []))

    def test_cleanup_failure_and_changed_input_cannot_qualify(self):
        for scenario, primary in (("cleanup_failure", "none"), ("changed", "input_changed")):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                case = MainCase(Path(directory), scenario)
                code, receipt = case.run()
                self.assertEqual(
                    (code, receipt["abiSubgateQualified"], receipt["primaryErrorClass"]), (2, False, primary)
                )

    def test_all_dispatches_keep_the_same_absolute_deadlines_and_closed_captures(self):
        with tempfile.TemporaryDirectory() as directory:
            case = MainCase(Path(directory))
            code, receipt = case.run()
            self.assertEqual(code, 0)
            self.assertEqual([(call[2], call[3], call[4]["cap"]) for call in case.calls], [(174, 177, 65536)] * 3)
            self.assertLess(json.loads(case.calls[0][1])["milliseconds"], 174000)
            for field in (
                "p03Verified",
                "ctypesVerified",
                "p1PrivacyVerified",
                "ordinaryEligible",
                "nativeAcceptance",
                "productionEnabled",
                "releaseQualified",
                "compilerApproved",
            ):
                self.assertIs(receipt[field], False)
            self.assertEqual(receipt["gates"], {f"G{index}": False for index in range(1, 7)})


class TestArchiveRefusals(unittest.TestCase):
    """Small genuine ZIP data and explicit metadata endpoints, no SDK modules."""

    def test_short_trailing_changed_hash_and_bad_pin_refuse_before_zip_use(self):
        value = archive_bytes([("c/Include/10.0.28000.0/um/a.h", b"owned")])
        for data, pin in (
            (value[:-1], small_pin(value)),
            (value + b"x", small_pin(value)),
            (value, small_pin(b"different")),
            (value, {"bytes": True, "sha512": "bad"}),
        ):
            with self.subTest(bytes=len(data)), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "archive.nupkg"
                path.write_bytes(data)
                with self.assertRaises(parent.Refused):
                    parent.archive_snapshot(path, pin, parent.time.monotonic() + 10)

    def test_snapshot_is_unaffected_by_later_archive_path_replacement(self):
        value = archive_bytes([("c/Include/10.0.28000.0/um/a.h", b"owned")])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "archive.nupkg"
            path.write_bytes(value)
            snapshot = parent.archive_snapshot(path, small_pin(value), parent.time.monotonic() + 10)
            path.write_bytes(b"replacement")
            parent.extract_headers(snapshot, "sdk", root, {}, parent.time.monotonic() + 10)
            self.assertEqual((root / "sdk/c/Include/10.0.28000.0/um/a.h").read_bytes(), b"owned")

    def test_unsafe_paths_and_wrong_versions_refuse(self):
        for name in (
            "../escape.h",
            "/absolute.h",
            "C:/drive.h",
            "x\\backslash.h",
            "x/Include/10.0.28000.0/um/NUL.h",
            "x/Include/10.0.28000.0/um/a.h:ads",
            "x/Include/10.0.28000.0/um/trailing. ",
            "c/Include/10.0.1.0/um/a.h",
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                value = archive_bytes([(name, b"owned")])
                with self.assertRaises(parent.Refused):
                    parent.extract_headers(value, "sdk", Path(directory), {}, parent.time.monotonic() + 10)

    def test_duplicate_case_destination_refuses_exclusively(self):
        value = archive_bytes(
            [("c/Include/10.0.28000.0/um/A.h", b"first"), ("c/Include/10.0.28000.0/um/a.h", b"second")]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(parent.Refused):
                parent.extract_headers(value, "sdk", root, {}, parent.time.monotonic() + 10)
            self.assertEqual((root / "sdk/c/Include/10.0.28000.0/um/A.h").read_bytes(), b"first")

    def test_special_modes_directory_aliases_and_encryption_refuse(self):
        import stat

        for mode, dos, name, flag in (
            (stat.S_IFLNK, 0, "a.h", 0),
            (stat.S_IFIFO, 0, "a.h", 0),
            (stat.S_IFREG, 0x10, "a.h", 0),
            (stat.S_IFREG, 0x400, "a.h", 0),
            (stat.S_IFREG, 0, "a.h/", 0),
            (stat.S_IFREG, 0, "a.h", 1),
        ):
            with self.subTest(mode=mode, dos=dos, name=name, flag=flag):
                member = zipfile.ZipInfo("c/Include/10.0.28000.0/um/" + name)
                member.external_attr = (mode << 16) | dos
                member.flag_bits = flag
                with self.assertRaises(parent.Refused):
                    parent.member_parts(member)

    def test_component_count_and_short_windows_path_boundaries(self):
        self.assertEqual(parent._component("a" * 255), "a" * 255)
        with self.assertRaises(parent.Refused):
            parent._component("a" * 256)
        self.assertEqual(len(parent.member_parts(zipfile.ZipInfo("/".join(["a"] * 31 + ["x.h"])))[0]), 32)
        with self.assertRaises(parent.Refused):
            parent.member_parts(zipfile.ZipInfo("/".join(["a"] * 32 + ["x.h"])))
        allowed = "C:\\" + "a" * 254 + "\\x"
        self.assertEqual(len(parent.windows_path(allowed)), 259)
        with self.assertRaises(parent.Refused):
            parent.windows_path("C:\\" + "a" * 255 + "\\x")

    def test_real_crc_damage_refuses(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("c/Include/10.0.28000.0/um/a.h", b"unique-owned-content")
        data = output.getvalue().replace(b"unique-owned-content", b"broken-owned-content", 1)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(parent.Refused):
                parent.extract_headers(data, "sdk", Path(directory), {}, parent.time.monotonic() + 10)

    def test_expanded_shared_limit_and_existing_file_refuse_without_overwrite(self):
        value = archive_bytes([("c/Include/10.0.28000.0/um/a.h", b"owned")])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory = {"earlier.h": {"bytes": parent.MAX_EXPANDED, "label": "sdk", "sha256": "a" * 64}}
            with self.assertRaises(parent.Refused):
                parent.extract_headers(value, "sdk", root, inventory, parent.time.monotonic() + 10)
            target = root / "sdk/c/Include/10.0.28000.0/um/a.h"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"prior-owned-file")
            with self.assertRaises(FileExistsError):
                parent.extract_headers(value, "sdk", root, {}, parent.time.monotonic() + 10)
            self.assertEqual(target.read_bytes(), b"prior-owned-file")

    def test_zip_entry_and_member_size_caps_precede_member_reads(self):
        member = zipfile.ZipInfo("c/Include/10.0.28000.0/um/a.h")
        member.file_size = parent.MAX_MEMBER + 1

        class MetadataArchive:
            def __init__(self, members):
                self.members = members

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def infolist(self):
                return self.members

            def open(self, *args):
                raise AssertionError("must refuse before member read")

        for members in ([member], [member] * (parent.MAX_ENTRIES + 1)):
            with self.subTest(count=len(members)), tempfile.TemporaryDirectory() as directory:
                with changed(((zipfile, "ZipFile", lambda value, members=members: MetadataArchive(members)),)):
                    with self.assertRaises(parent.Refused):
                        parent.extract_headers(
                            b"owned metadata protocol", "sdk", Path(directory), {}, parent.time.monotonic() + 10
                        )

    def test_compiler_environment_refuses_ambient_switches_and_drops_other_inputs(self):
        compiler, _, _, tooling = command_fixture()
        environment = {"SYSTEMROOT": r"C:\Windows", "HTTP_PROXY": "owned-proxy", "USERPROFILE": r"C:\user"}
        clean = parent.compiler_environment(environment, compiler, tooling)
        self.assertEqual(set(clean), {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "TEMP", "TMP", "VSLANG"})
        self.assertEqual(clean["VSLANG"], "1033")
        for variable in ("CL", "_CL_", "INCLUDE", "LIB", "LIBPATH"):
            with self.subTest(variable=variable), self.assertRaises(parent.Refused):
                parent.compiler_environment(environment | {variable: "/FIowned.h"}, compiler, tooling)


class TestCommandAndInputRefusals(unittest.TestCase):
    """Actual builders/input rechecks; no installed compiler or SDK is opened."""

    def test_source_units_wrapper_bytes_and_marker_are_independent_requirements(self):
        for variant in ("omit-unit", "wrapper-bytes", "offset", "missing-marker", "positive-error"):
            with self.subTest(variant=variant):
                positive, negative, bindings = proof_records()
                if variant == "omit-unit":
                    negative["arguments"] = negative["arguments"][:-1]
                elif variant == "wrapper-bytes":
                    bindings["inputs"]["wrappers"]["task155_nt.cpp"] += "#define not_frozen 1\n"
                elif variant == "offset":
                    negative["arguments"] = list(positive["arguments"])
                elif variant == "missing-marker":
                    negative["capture"]["stdout"] = negative["capture"]["stdout"].replace(
                        b"TASK155_LINK_NAME_OFFSET", b"other_assertion"
                    )
                else:
                    positive["capture"]["stdout"] += b"error C2338: unrelated_assertion\n"
                with self.assertRaises(parent.Refused):
                    parent.compiler_proof(positive, negative, bindings)

    def test_empty_ambiguous_or_injected_command_paths_refuse(self):
        compiler, abi, roots, tooling = command_fixture()
        for selected in (
            (),
            roots * 2,
            roots + ("@response.rsp",),
            (r"\\server\share\headers",),
            (r"C:\safe\..\outside",),
        ):
            with self.subTest(roots=selected), self.assertRaises(parent.Refused):
                parent.compiler_inputs(compiler, abi, selected, tooling)
        for changed_compiler in (r"C:\tool\clang.exe", compiler + '"/link', r"C:\tool\cl.exe:stream"):
            with self.subTest(compiler=changed_compiler), self.assertRaises(parent.Refused):
                parent.compiler_inputs(changed_compiler, abi, roots, tooling)

    def test_duplicate_normal_include_rows_are_allowed_without_banners(self):
        positive, negative, bindings = proof_records()
        header = next(path for path in bindings["tracePaths"] if path.endswith("Windows.h"))
        row = f"Note: including file:\t\t{header}\n".encode()
        positive["capture"]["stdout"] += row
        negative["capture"]["stdout"] += row
        self.assertTrue(parent.compiler_proof(positive, negative, bindings)["qualified"])

    def test_reparse_metadata_is_rejected_before_directory_descent(self):
        import stat

        class MetadataPath:
            def lstat(self):
                return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)

        with self.assertRaises(parent.Refused):
            parent._ordinary(MetadataPath(), directory=True)

    def test_header_roles_require_label_version_and_unique_physical_root(self):
        entries = {
            "sdk": [
                ("c/Include/10.0.28000.0/um/" + name, b"owned")
                for name in ("Windows.h", "winternl.h", "aclapi.h", "sddl.h")
            ]
            + [("c/Include/10.0.28000.0/shared/ntdef.h", b"owned"), ("c/Include/10.0.28000.0/ucrt/stdio.h", b"owned")],
            "wdk": [("c/Include/10.0.28000.0/km/" + name, b"owned") for name in ("ntifs.h", "wdm.h", "crt/owned.h")],
        }
        with tempfile.TemporaryDirectory() as directory:
            root, inventory = Path(directory), {}
            for label, members in entries.items():
                parent.extract_headers(archive_bytes(members), label, root, inventory, parent.time.monotonic() + 10)
            roles = parent.header_roles(root, inventory)
            self.assertEqual(tuple(roles), ("sdk:um", "sdk:shared", "sdk:ucrt", "wdk:km", "wdk:km/crt"))
            missing = dict(inventory)
            del missing["sdk/c/Include/10.0.28000.0/um/Windows.h"]
            missing["sdk-x64/c/Include/10.0.28000.0/um/Windows.h"] = {
                "label": "sdk-x64",
                "bytes": 1,
                "sha256": "a" * 64,
            }
            with self.assertRaises(parent.Refused):
                parent.header_roles(root, missing)
            ambiguous = dict(inventory)
            ambiguous["sdk/other/Include/10.0.28000.0/um/Windows.h"] = {"label": "sdk", "bytes": 1, "sha256": "a" * 64}
            with self.assertRaises(parent.Refused):
                parent.header_roles(root, ambiguous)

    def test_actual_file_recheck_detects_same_size_changed_header_and_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            header = root / "owned.h"
            header.write_bytes(b"aaaa")
            expected = parent.file_fact(header, parent.MAX_MEMBER, parent.time.monotonic() + 10)
            compiler = root / "compiler-data"
            compiler.write_bytes(b"public data; never executable")
            compiler_fact = parent.file_fact(compiler, parent.MAX_TOOL, parent.time.monotonic() + 10)
            context = {"sourceHashes": {}, "native": _data_root}
            compiler_name, abi, roots, tooling_name = command_fixture()
            inputs = parent.compiler_inputs(compiler_name, abi, roots, tooling_name)
            declaration_path = root / "default.txt"
            declaration_path.write_bytes(b"14.44\n")
            declaration = {
                "path": str(declaration_path),
                "version": "14.44",
                **parent.file_fact(declaration_path, 128, parent.time.monotonic() + 10),
            }
            bindings = {
                "compiler": compiler_name,
                "abi": abi,
                "includeRoots": roots,
                "tooling": tooling_name,
                "inputs": inputs,
                "compilerFact": compiler_fact,
                "toolsetDeclaration": declaration,
                "files": {str(header): expected},
                "wrapperHashes": {
                    name: hashlib.sha256(text.encode()).hexdigest() for name, text in inputs["wrappers"].items()
                },
            }
            for name, text in inputs["wrappers"].items():
                (root / name).write_bytes(text.encode("ascii"))
            real_path = parent.Path

            def path_role(value):
                # Only two explicit Windows spelling roles map to real owned
                # local data files. Canonical native data hashes stay unchanged.
                return {compiler_name: compiler, tooling_name: root}.get(str(value), real_path(value))

            original_spelling = parent.windows_path

            def spelling(value):
                return value if value == str(declaration_path) else original_spelling(value)

            with changed(((parent, "Path", path_role), (parent, "windows_path", spelling))):
                parent.recheck_inputs(context, bindings, parent.time.monotonic() + 10)
                header.write_bytes(b"bbbb")
                with self.assertRaises(parent.Refused) as failure:
                    parent.recheck_inputs(context, bindings, parent.time.monotonic() + 10)
                self.assertEqual(failure.exception.reason, "input_changed")
                header.write_bytes(b"aaaa")
                (root / "task155_nt.cpp").write_bytes(b"changed owned wrapper")
                with self.assertRaises(parent.Refused):
                    parent.recheck_inputs(context, bindings, parent.time.monotonic() + 10)
            self.assertIs(parent.Path, real_path)

    def test_compiler_discovery_refuses_missing_installation_and_declaration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Microsoft Visual Studio").mkdir()
            environment = {"PROGRAMFILES": str(root)}
            with self.assertRaises(parent.Refused):
                parent.compiler_profile(environment, parent.time.monotonic() + 10)
            for version in ("14.44", "14.45"):
                compiler = (
                    root / "Microsoft Visual Studio/2022/Enterprise/VC/Tools/MSVC" / version / "bin/Hostx64/x64/cl.exe"
                )
                compiler.parent.mkdir(parents=True)
                compiler.write_bytes(b"owned data, never executed")
            with self.assertRaises(parent.Refused):
                parent.compiler_profile(environment, parent.time.monotonic() + 10)

    def test_tooling_inventory_rejects_unexpected_file_addition_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before = parent.tooling_inventory(root, parent.time.monotonic() + 10)
            (root / "unexpected.obj").write_bytes(b"owned")
            self.assertNotEqual(parent.tooling_inventory(root, parent.time.monotonic() + 10), before)
            import stat

            followed = []

            class LinkEntry:
                path = str(root / "link-observation")

                def stat(self, *, follow_symlinks):
                    followed.append(follow_symlinks)
                    return SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0)

            class Entries:
                def __enter__(self):
                    return iter((LinkEntry(),))

                def __exit__(self, *args):
                    return False

            with changed(((os, "scandir", lambda path: Entries()),)):
                with self.assertRaises(parent.Refused):
                    parent.tooling_inventory(root, parent.time.monotonic() + 10)
            self.assertEqual(followed, [False])

    def test_wrong_platform_refuses_before_source_or_process_boundary(self):
        output = io.StringIO()
        with changed(((parent, "sys", SimpleNamespace(platform="darwin", maxsize=2**63 - 1)), (os, "environ", {}))):
            with contextlib.redirect_stdout(output):
                code = parent.main()
        self.assertEqual((code, json.loads(output.getvalue())["reason"]), (2, "platform_ineligible"))


class TestSourceAndFilesystemContracts(unittest.TestCase):
    """Real source readers/forests with owned Git/tool metadata protocol endpoints."""

    def test_source_capture_preserves_cancel_timeout_and_overflow_categories(self):
        for field, wanted in (("cancelled", "cancelled"), ("timeout", "timeout"), ("overflow", "capture_overflow")):
            with self.subTest(field=field):
                value = capture()
                value[field] = True
                with changed(((parent.signature, "bounded_process", lambda *args, value=value, **kwargs: value),)):
                    try:
                        parent._source_capture(["owned-git"], Path("."), {}, 174, 177)
                    except KeyboardInterrupt:
                        actual = "cancelled"
                    except parent.Refused as error:
                        actual = error.reason
                    else:
                        actual = "accepted"
                self.assertEqual(actual, wanted)

    def test_actual_source_binding_accepts_exact_bytes_and_refuses_changed_git_blob(self):
        source_root = Path(parent.__file__).resolve().parents[2]
        for mismatched in (False, True):
            with self.subTest(mismatched=mismatched), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                git, pwsh = root / "git.exe", root / "pwsh.exe"
                git.write_bytes(b"owned public-tool metadata")
                pwsh.write_bytes(b"owned public-tool metadata")
                environment = {
                    "TASK155_OBSERVER": str(source_root),
                    "TASK155_PIN_ROOT": str(_data_root),
                    "RUNNER_TEMP": str(root),
                    "TASK155_PWSH": str(pwsh),
                    "GITHUB_SHA": "a" * 40,
                }
                heads, observed = [], []

                def process(
                    arguments,
                    payload,
                    cwd,
                    work,
                    retirement,
                    *,
                    heads=heads,
                    observed=observed,
                    mismatched=mismatched,
                    **kwargs,
                ):
                    observed.append((tuple(arguments), work, retirement, kwargs["cap"]))
                    if arguments[-2:] == ["rev-parse", "HEAD"]:
                        heads.append(True)
                        value = ("a" * 40 if len(heads) == 1 else parent.signature.PIN_SOURCE).encode()
                    else:
                        revision, relative = arguments[-1].split(":", 1)
                        data_root = _data_root if revision == parent.signature.PIN_SOURCE else source_root
                        value = (data_root / relative).read_bytes()
                        if mismatched and relative == parent.SOURCE_PATHS[0]:
                            value += b"# changed modeled blob"
                    return capture(value)

                with changed(
                    (
                        (
                            parent.signature,
                            "public_program",
                            lambda value, roots, name, git=git, pwsh=pwsh: str(git if name == "git.exe" else pwsh),
                        ),
                        (parent.signature, "bounded_process", process),
                        (shutil, "which", lambda name, git=git: str(git)),
                    )
                ):
                    deadline = parent.time.monotonic() + 10
                    if mismatched:
                        with self.assertRaises(parent.Refused):
                            parent.source_context(environment, deadline, deadline + 3)
                    else:
                        context = parent.source_context(environment, deadline, deadline + 3)
                        self.assertEqual(
                            set(context["sourceHashes"]), set(parent.MANAGED_HASHES) | set(parent.SOURCE_PATHS)
                        )
                        self.assertEqual(context["pins"], canonical_pins())
                self.assertTrue(observed)
                self.assertTrue(all(row[3] == 262144 for row in observed))

    def test_missing_or_new_target_files_refuse_before_header_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "unknown-target.dll").write_bytes(b"data only")
            with self.assertRaises(parent.Refused):
                parent.prepare_inputs({"pins": canonical_pins()}, root, parent.time.monotonic() + 10)

    def test_extractor_refuses_unsupported_codec_and_selected_count_overflow(self):
        value = io.BytesIO()
        with zipfile.ZipFile(value, "w", compression=zipfile.ZIP_BZIP2) as archive:
            archive.writestr("c/Include/10.0.28000.0/um/a.h", b"owned")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(parent.Refused):
                parent.extract_headers(value.getvalue(), "sdk", Path(directory), {}, parent.time.monotonic() + 10)
        tiny = archive_bytes([("c/Include/10.0.28000.0/um/a.h", b"owned")])
        inventory = {
            f"prior/{index}": {"label": "sdk", "bytes": 0, "sha256": "a" * 64} for index in range(parent.MAX_ENTRIES)
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(parent.Refused):
                parent.extract_headers(tiny, "sdk", Path(directory), inventory, parent.time.monotonic() + 10)

    def test_traced_header_inventory_hashes_detect_compiler_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "compiler-data"
            compiler.write_bytes(b"aaaa")
            fact = parent.file_fact(compiler, parent.MAX_TOOL, parent.time.monotonic() + 10)
            compiler.write_bytes(b"bbbb")
            context = {"sourceHashes": {}, "native": _data_root}
            with self.assertRaises(parent.Refused) as failure:
                parent.recheck_inputs(
                    context, {"compiler": str(compiler), "compilerFact": fact}, parent.time.monotonic() + 10
                )
            self.assertEqual(failure.exception.reason, "input_changed")

    def test_source_record_type_and_runtime_gate_false_fields_are_closed(self):
        fixture = parent.capsule({"GITHUB_SHA": "not-a-hash", "USER_DATA": "must-not-appear"})
        encoded = json.dumps(fixture)
        self.assertEqual(fixture["observer"], "unbound")
        self.assertNotIn("must-not-appear", encoded)
        self.assertFalse(fixture["abiSubgateQualified"])
        self.assertTrue(all(value is False for value in fixture["gates"].values()))


class TestPreparationDataContract(unittest.TestCase):
    """Actual archive/forest preparation with explicit path/discovery delegates."""

    def test_actual_prepare_inputs_hashes_small_archive_and_msvc_data_forests(self):
        entries = {
            "sdk": [
                ("c/Include/10.0.28000.0/um/" + name, b"owned")
                for name in ("Windows.h", "winternl.h", "aclapi.h", "sddl.h")
            ]
            + [("c/Include/10.0.28000.0/shared/ntdef.h", b"owned"), ("c/Include/10.0.28000.0/ucrt/stdio.h", b"owned")],
            "wdk": [("c/Include/10.0.28000.0/km/" + name, b"owned") for name in ("ntifs.h", "wdm.h", "crt/owned.h")],
            "sdk-x64": [("public-metadata.txt", b"owned")],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tooling = root / "public-tooling"
            tooling.mkdir()
            pins = []
            for label in parent.signature.LABELS:
                value = archive_bytes(entries[label])
                (tooling / (label + ".nupkg")).write_bytes(value)
                pins.append({"label": label, **small_pin(value)})
            (tooling / "public-unsigned-control.nupkg").write_bytes(b"owned protocol data")
            compiler, include = root / "compiler-data", root / "msvc-include"
            compiler.write_bytes(b"owned data, never executable")
            include.mkdir()
            for name in ("cstddef", "type_traits"):
                (include / name).write_bytes(b"owned header data")
            original_path, original_builder = parent.windows_path, parent.compiler_inputs

            def path_spelling(value):
                return value if value.startswith(str(root)) else original_path(value)

            def commands(*args):
                # Filesystem/spelling profile only: this unit does not qualify
                # a Windows tool, command execution, signatures or declarations.
                return original_builder(*command_fixture())

            fact = parent.file_fact(compiler, parent.MAX_TOOL, parent.time.monotonic() + 10)
            declaration = {"version": "14.44", "sha256": "d" * 64}
            with changed(
                (
                    (parent, "windows_path", path_spelling),
                    (parent, "compiler_profile", lambda environment, deadline: (compiler, include, fact, declaration)),
                    (parent, "compiler_inputs", commands),
                    (parent, "compiler_environment", lambda *args: {"VSLANG": "1033"}),
                )
            ):
                binding = parent.prepare_inputs(
                    {"pins": tuple(pins), "abi": command_fixture()[1], "environment": {}},
                    tooling,
                    parent.time.monotonic() + 10,
                )
            self.assertEqual(binding["headerCount"], 11)
            self.assertEqual(len(binding["files"]), 11)
            self.assertEqual(set(binding["wrapperHashes"]), set(parent.WRAPPERS))
            self.assertFalse(
                any(
                    path.suffix.lower() in {".dll", ".exe", ".lib", ".sys", ".ps1"}
                    for path in (tooling / "headers").rglob("*")
                )
            )

    def test_deadline_exhaustion_does_not_open_even_an_empty_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(parent.signature.Refused):
                parent.extract_headers(archive_bytes([]), "sdk", Path(directory), {}, parent.time.monotonic() - 1)


class TestCompilerDefaultProfile(unittest.TestCase):
    """Owned filesystem data only; this never opens an installed compiler."""

    def installation(self, root, declaration=b"14.44\r\n", *, year="2022"):
        enterprise = root / ("Microsoft Visual Studio/" + year + "/Enterprise")
        metadata = enterprise / "VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt"
        metadata.parent.mkdir(parents=True)
        metadata.write_bytes(declaration)
        for version in ("14.44", "14.99"):
            compiler = enterprise / "VC/Tools/MSVC" / version / "bin/Hostx64/x64/cl.exe"
            compiler.parent.mkdir(parents=True)
            compiler.write_bytes(b"owned metadata fixture, never executable")
            (enterprise / "VC/Tools/MSVC" / version / "include").mkdir()
        return enterprise, metadata

    def test_exact_declared_default_is_selected_with_other_versions_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.installation(root)
            actual = "refused"
            original_path = parent.windows_path

            def spelling(value):
                return value if value.startswith(str(root)) else original_path(value)

            with changed(((parent, "windows_path", spelling),)):
                try:
                    profile = parent.compiler_profile({"PROGRAMFILES": str(root)}, parent.time.monotonic() + 10)
                except parent.Refused:
                    pass
                else:
                    actual = profile[0].parents[3].name
            self.assertEqual(actual, "14.44")

    def test_missing_malformed_oversized_or_non_ascii_declaration_refuses(self):
        variants = (
            b"",
            b" 14.44",
            b"14.44 ",
            b"14.44\n\n",
            b"14.44\r",
            b"14.44 14.99",
            b"../14.44",
            b"14.44\x00",
            b"14.44\xff",
            b"1" * 129,
        )
        for declaration in variants:
            with self.subTest(declaration=declaration), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.installation(root, declaration)
                original_path = parent.windows_path
                with changed(
                    (
                        (
                            parent,
                            "windows_path",
                            lambda value, root=root, original_path=original_path: (
                                value if value.startswith(str(root)) else original_path(value)
                            ),
                        ),
                    )
                ):
                    with self.assertRaises(parent.Refused):
                        parent.compiler_profile({"PROGRAMFILES": str(root)}, parent.time.monotonic() + 10)

    def test_default_declaration_accepts_only_single_optional_terminal_newline(self):
        for raw in (b"14.44", b"14.44\n", b"14.44\r\n"):
            with self.subTest(raw=raw):
                self.assertEqual(parent._declared_toolset(raw), "14.44")

    def test_ambiguous_installations_missing_declaration_and_missing_selected_path_refuse(self):
        for scenario in ("ambiguous", "missing-declaration", "missing-selected"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _, metadata = self.installation(root)
                if scenario == "ambiguous":
                    self.installation(root, year="2025")
                elif scenario == "missing-declaration":
                    metadata.unlink()
                else:
                    metadata.write_bytes(b"14.77\n")
                original_path = parent.windows_path
                with changed(
                    (
                        (
                            parent,
                            "windows_path",
                            lambda value, root=root, original_path=original_path: (
                                value if value.startswith(str(root)) else original_path(value)
                            ),
                        ),
                    )
                ):
                    with self.assertRaises(parent.Refused):
                        parent.compiler_profile({"PROGRAMFILES": str(root)}, parent.time.monotonic() + 10)

    def test_changed_default_bytes_are_rejected_on_final_input_recheck(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "compiler-data"
            compiler.write_bytes(b"owned compiler metadata, never executed")
            metadata = root / "Microsoft.VCToolsVersion.default.txt"
            metadata.write_bytes(b"14.44\n")
            original_path = parent.windows_path
            with changed(
                (
                    (
                        parent,
                        "windows_path",
                        lambda value: value if value.startswith(str(root)) else original_path(value),
                    ),
                )
            ):
                declaration = parent.toolset_declaration(metadata, parent.time.monotonic() + 10)
                compiler_fact = parent.file_fact(compiler, parent.MAX_TOOL, parent.time.monotonic() + 10)
                metadata.write_bytes(b"14.99\n")
                with self.assertRaises(parent.Refused):
                    parent.recheck_inputs(
                        {"sourceHashes": {}, "native": _data_root},
                        {"compiler": str(compiler), "compilerFact": compiler_fact, "toolsetDeclaration": declaration},
                        parent.time.monotonic() + 10,
                    )

    def test_reparse_declaration_metadata_refuses_before_file_read(self):
        import stat

        with tempfile.TemporaryDirectory() as directory:

            class MetadataFile:
                parent = Path(directory)

                def __str__(self):
                    return r"C:\public\Microsoft.VCToolsVersion.default.txt"

                def lstat(self):
                    return SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0x400)

                def open(self, *args):
                    raise AssertionError("must refuse before reading reparse metadata")

            with self.assertRaises(parent.Refused):
                parent.toolset_declaration(MetadataFile(), parent.time.monotonic() + 10)


@contextlib.contextmanager
def windows_zip_separators():
    """Delegate only CPython's Windows filename-separator postcondition.

    Real ZipInfo construction and real ZIP writing/reading/CRC remain active.
    No OS/platform global or installed SDK module is replaced.
    """
    original = zipfile.ZipInfo

    class SeparatorInfo(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.filename = self.filename.replace("\\", "/")

    with changed(((zipfile, "ZipInfo", SeparatorInfo),)):
        yield


class TestWindowsFixtureContracts(unittest.TestCase):
    """Actual fixture paths under narrowly forced stdlib Windows semantics."""

    def test_zip_fixture_retains_deliberately_unsafe_raw_spelling(self):
        raw = r"x\backslash.h"
        with windows_zip_separators():
            value = archive_bytes([(raw, b"owned")])
            self.assertIn(raw.encode("ascii"), value)
            with zipfile.ZipFile(io.BytesIO(value)) as archive:
                info = archive.infolist()[0]
                self.assertEqual((info.orig_filename, info.filename), (raw, "x/backslash.h"))

    def test_normalized_original_spelling_is_refused_before_header_selection(self):
        with windows_zip_separators():
            info = zipfile.ZipInfo(r"x\backslash.h")
            self.assertEqual((info.orig_filename, info.filename), (r"x\backslash.h", "x/backslash.h"))
            with self.assertRaises(parent.Refused):
                parent.member_parts(info)

    def test_canonical_zip_entries_remain_valid_through_real_parser(self):
        name = "c/Include/10.0.28000.0/um/Windows.h"
        with windows_zip_separators(), tempfile.TemporaryDirectory() as directory:
            value = archive_bytes([(name, b"owned canonical header")])
            with zipfile.ZipFile(io.BytesIO(value)) as archive:
                info = archive.infolist()[0]
                self.assertEqual((info.orig_filename, info.filename), (name, name))
            root = Path(directory)
            parent.extract_headers(value, "sdk", root, {}, parent.time.monotonic() + 10)
            self.assertEqual((root / "sdk" / name).read_bytes(), b"owned canonical header")

    def test_original_unsafe_archive_cases_reject_under_windows_constructor(self):
        outcome = unittest.TestResult()
        with windows_zip_separators():
            TestArchiveRefusals("test_unsafe_paths_and_wrong_versions_refuse").run(outcome)
        self.assertTrue(outcome.wasSuccessful(), "original unsafe-member fixture did not reject")

    def test_original_wrapper_recheck_uses_exact_bytes_under_windows_text_newlines(self):
        original = Path.write_text

        def windows_text(path, value, *args, **kwargs):
            if path.name in parent.WRAPPERS and value.startswith("#define TASK155_PUBLIC"):
                kwargs["newline"] = "\r\n"
                kwargs.setdefault("encoding", "ascii")
            return original(path, value, *args, **kwargs)

        outcome = unittest.TestResult()
        with changed(((Path, "write_text", windows_text),)):
            TestCommandAndInputRefusals("test_actual_file_recheck_detects_same_size_changed_header_and_wrapper").run(
                outcome
            )
        self.assertTrue(outcome.wasSuccessful(), "original wrapper fixture changed its expected bytes")


if __name__ == "__main__":
    try:
        program = unittest.main(verbosity=2, exit=False)
    finally:
        builtins.__import__ = _original_import
        for target, name, value in reversed(_saved_startups):
            setattr(target, name, value)
        _guard_active = False
    restored = all(getattr(target, name) is value for target, name, value in _saved_startups)
    print(
        json.dumps(
            {
                "runtimeGuardAttempts": len(_attempts),
                "importHookRestored": builtins.__import__ is _original_import,
                "startupHooksRestored": restored,
            }
        )
    )
    raise SystemExit(0 if program.result.wasSuccessful() and not _attempts and restored else 1)
