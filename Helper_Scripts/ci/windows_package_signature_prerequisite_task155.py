"""Separate hosted Task155 public-package prerequisite; import is pure stdlib."""

import ast
import base64
import hashlib
import hmac
import json
import math
import ntpath
import re
import sys
import time
from pathlib import Path

PIN_SOURCE = "571df6aab430b9eae2930b51de5125e393a6ddb2"
PIN_PATH = "Helper_Scripts/ci/windows_anchored_contract_probe_task155.py"
PIN_HASH = "72f8595c13ade6b2fefb62452dae6ad35ab2dd12e10ee4b54602fc37d6da598f"
APPLICATION_SOURCE = "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"
BRANCH = "refs/heads/codex/uat390-391-controlled-qualification-20261203"
LABELS = ("wdk", "sdk-x64", "sdk")
PACKAGE_IDS = ("Microsoft.Windows.WDK.x64", "Microsoft.Windows.SDK.CPP.x64", "Microsoft.Windows.SDK.CPP")
VERSION = "10.0.28000.3231"
NUGET_HASHES = {
    "NuGet.Common.dll": "280c339143bf998e8222e413c1f62dfab7475f33a5c480bad36122cc65faa99c",
    "NuGet.Versioning.dll": "81c1f47edfba334d5c03d53dfcc4de610ce7eb39db19a228d71d89c671970531",
    "NuGet.Frameworks.dll": "bbdea0f636740f634c29996d85d3ace5c632f040c950c249939b110a9b96520b",
    "NuGet.Configuration.dll": "c1d9997f6ec6913139ac66c3bf0bd01fb4329ccf6b7d4f9d95e3b881b881890b",
    "NuGet.Packaging.dll": "a746dd7e0e4abd09460b3b601e5e7f8f044faab33814e40752ee3dbf39b77bef",
}
POLICY = {
    "allowUnsigned": False,
    "allowIllegal": False,
    "allowUntrusted": False,
    "allowIgnoreTimestamp": False,
    "allowMultipleTimestamps": True,
    "allowNoTimestamp": True,
    "allowUnknownRevocation": False,
    "reportUnknownRevocation": True,
    "verificationTarget": "All",
    "signaturePlacement": "Any",
    "signatureBehavior": "IfExists",
    "revocationMode": "Online",
}
CONTROL_FACTS = {
    "unsignedRejected": True,
    "unsignedCode": "NU3004",
    "integrityOriginalAccepted": True,
    "integrityMismatchRejected": True,
    "integrityCode": "NU3008",
}
MAX_OUTPUT = 65536
MAX_INPUT = 16384
REASONS = frozenset(
    (
        "none",
        "platform_ineligible",
        "source_mismatch",
        "prerequisite_missing",
        "verifier_incompatible",
        "dependency_unbound",
        "dependency_initial_record_limit",
        "dependency_final_record_limit",
        "telemetry_service_present",
        "package_mismatch",
        "signature_rejected",
        "timeout",
        "capture_overflow",
        "child_failed",
        "cleanup_failed",
        "internal_error",
        "control_failed",
        "acquisition_failed",
        "cancelled",
    )
)
SOURCE_PATHS = (
    "Helper_Scripts/ci/windows_package_signature_prerequisite_task155.py",
    "Helper_Scripts/ci/windows_package_signature_prerequisite_task155.ps1",
    "Helper_Scripts/ci/test_windows_package_signature_prerequisite_task155.py",
    ".github/workflows/windows-package-signature-prerequisite-task155.yml",
)
ENV_KEYS = (
    "GITHUB_ACTIONS",
    "GITHUB_EVENT_NAME",
    "GITHUB_REF",
    "GITHUB_RUN_ATTEMPT",
    "GITHUB_SHA",
    "TASK155_OBSERVER",
    "TASK155_PIN_ROOT",
    "TASK155_PWSH",
    "RUNNER_TEMP",
    "RUNNER_TOOL_CACHE",
    "PROGRAMFILES",
    "PROGRAMDATA",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "PATH",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "TEMP",
    "TMP",
    "COMSPEC",
    "PATHEXT",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
)


class Refused(ValueError):
    """A finite public refusal, never exception text or a private path."""

    def __init__(self, reason, observations=None):
        if reason not in REASONS:
            reason = "internal_error"
        self.reason = reason
        self.observations = observations
        super().__init__(reason)


def literal_pins(source):
    """Read only the two literal assignments; never execute the held helper."""
    if type(source) is not bytes or len(source) > 262144:
        raise Refused("source_mismatch")
    try:
        values = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign):
                targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
                for name in ("PACKAGE_VERSION", "PACKAGES"):
                    if name in targets:
                        if name in values or len(node.targets) != 1:
                            raise ValueError("Duplicate literal")
                        values[name] = ast.literal_eval(node.value)
        packages = values["PACKAGES"]
        if values["PACKAGE_VERSION"] != VERSION or type(packages) is not tuple or len(packages) != 3:
            raise ValueError("Invalid literal inventory")
        pins = []
        for label, package, expected_id in zip(LABELS, packages, PACKAGE_IDS, strict=True):
            if type(package) is not tuple or len(package) != 3:
                raise ValueError("Invalid literal tuple")
            identity, size, digest = package
            if (
                identity != expected_id
                or type(size) is not int
                or not 0 < size < 512 * 1024**2
                or type(digest) is not str
                or len(base64.b64decode(digest, validate=True)) != 64
            ):
                raise ValueError("Invalid literal value")
            pins.append(
                {
                    "label": label,
                    "id": identity,
                    "version": VERSION,
                    "bytes": size,
                    "sha512": digest,
                    "url": f"https://api.nuget.org/v3-flatcontainer/{identity.lower()}/{VERSION}/{identity.lower()}.{VERSION}.nupkg",
                }
            )
        return tuple(pins)
    except (ValueError, SyntaxError, KeyError, TypeError) as error:
        raise Refused("source_mismatch") from error


def pins_from_source(source):
    """Bind immutable Native571 bytes before parsing their canonical literal data."""
    if type(source) is not bytes or not hmac.compare_digest(hashlib.sha256(source).hexdigest(), PIN_HASH):
        raise Refused("source_mismatch")
    return literal_pins(source)


def seconds_left(deadline, now):
    """Keep work and retirement within the one absolute parent deadline."""
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (deadline, now)):
        raise Refused("timeout")
    if deadline <= now:
        raise Refused("timeout")
    return deadline - now


def admitted(environment, platform):
    """Refuse local entry before importing or starting any hosted runtime."""
    required = ("TASK155_OBSERVER", "TASK155_PIN_ROOT", "TASK155_PWSH", "RUNNER_TEMP")
    if any(
        type(environment.get(key)) is not str
        or not ntpath.isabs(environment[key])
        or re.fullmatch(r"[A-Za-z]:", ntpath.splitdrive(environment[key])[0]) is None
        or "\x00" in environment[key]
        or len(environment[key]) > 500
        for key in required
    ):
        return False
    return (
        platform == "win32"
        and environment.get("GITHUB_ACTIONS") == "true"
        and environment.get("GITHUB_EVENT_NAME") == "push"
        and environment.get("GITHUB_REF") == BRANCH
        and environment.get("GITHUB_RUN_ATTEMPT") == "1"
        and type(environment.get("GITHUB_SHA")) is str
        and re.fullmatch(r"[0-9a-f]{40}", environment["GITHUB_SHA"]) is not None
    )


def child_request(pins, tooling, seconds):
    """Build fixed public input; paths are private IPC, never capsule fields."""
    if (
        type(tooling) is not str
        or len(tooling) > 220
        or "\x00" in tooling
        or re.fullmatch(r"[A-Za-z]:", ntpath.splitdrive(tooling)[0]) is None
        or not ntpath.isabs(tooling)
        or ".." in tooling.replace("/", "\\").split("\\")
        or type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or not 0 < seconds <= 177
    ):
        raise Refused("source_mismatch")
    if type(pins) is not tuple or len(pins) != 3:
        raise Refused("source_mismatch")
    packages = []
    for label, identity, pin in zip(LABELS, PACKAGE_IDS, pins, strict=True):
        if (
            type(pin) is not dict
            or set(pin) != {"label", "id", "version", "bytes", "sha512", "url"}
            or pin["label"] != label
            or pin["id"] != identity
            or pin["version"] != VERSION
            or type(pin["bytes"]) is not int
            or not 0 < pin["bytes"] < 512 * 1024**2
            or type(pin["sha512"]) is not str
            or re.fullmatch(r"[A-Za-z0-9+/]{86}==", pin["sha512"]) is None
            or pin["url"]
            != f"https://api.nuget.org/v3-flatcontainer/{identity.lower()}/{VERSION}/{identity.lower()}.{VERSION}.nupkg"
        ):
            raise Refused("source_mismatch")
        packages.append(dict(pin))
    payload = json.dumps(
        {
            "schema": "task155-managed-input-v1",
            "milliseconds": max(1, int(seconds * 1000)),
            "tooling": tooling,
            "packages": packages,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    if len(payload) > MAX_INPUT:
        raise Refused("source_mismatch")
    return payload


def unique_fields(pairs):
    """Reject duplicate JSON keys rather than accepting a hidden last value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def assembly_rows(rows):
    """Validate bounded public dependency facts without accepting a fallback family."""
    if type(rows) is not list or len(rows) > 128:
        raise Refused("dependency_unbound")
    names = set()
    pinned = set()
    for row in rows:
        if type(row) is not dict or set(row) != {
            "name",
            "identity",
            "root",
            "file",
            "sha256",
            "bytes",
            "scope",
            "locationBound",
        }:
            raise Refused("dependency_unbound")
        name = row["name"]
        if (
            type(name) is not str
            or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) is None
            or name in names
            or row["file"] != name + ".dll"
            or type(row["identity"]) is not str
            or not 1 <= len(row["identity"]) <= 512
            or re.fullmatch(r"[A-Za-z0-9_.=, -]+", row["identity"]) is None
            or not row["identity"].startswith(name + ", Version=")
            or row["root"] not in {"sdk8", "powershell", "runtime"}
            or type(row["sha256"]) is not str
            or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None
            or type(row["bytes"]) is not int
            or not 0 < row["bytes"] <= 100 * 1024**2
            or row["locationBound"] is not True
        ):
            raise Refused("dependency_unbound")
        names.add(name)
        if name.startswith("NuGet."):
            filename = name + ".dll"
            if (
                filename not in NUGET_HASHES
                or row["scope"] != "nuget-pinned"
                or row["root"] != "sdk8"
                or row["sha256"] != NUGET_HASHES[filename]
                or not row["identity"].startswith(name + ", Version=6.11.2.1,")
            ):
                raise Refused("dependency_unbound")
            pinned.add(filename)
        elif row["scope"] != "platform" or not (
            name.startswith(("System.", "Microsoft.Win32.")) or name in {"Newtonsoft.Json", "netstandard", "mscorlib"}
        ):
            raise Refused("dependency_unbound")
    return pinned


def read_reply(raw, pins):
    """Accept only the complete actual child result with every prerequisite true."""
    if type(raw) is not bytes or not raw or len(raw) > MAX_OUTPUT:
        raise Refused("capture_overflow")
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
        if type(result) is not dict or set(result) != {
            "schema",
            "status",
            "reason",
            "policy",
            "telemetry",
            "assemblies",
            "closure",
            "packages",
            "controls",
            "cleanupConfirmed",
            "primaryErrorClass",
            "platform",
        }:
            raise ValueError("Invalid result fields")
        if (
            result["schema"] != "task155-managed-signatures-v1"
            or result["reason"] not in REASONS
            or result["primaryErrorClass"] not in REASONS
            or type(result["cleanupConfirmed"]) is not bool
        ):
            raise ValueError("Invalid result category")
        pinned = assembly_rows(result["assemblies"])
        platform = result["platform"]
        if (
            type(platform) is not dict
            or set(platform) != {"powershell", "dotnet", "windows"}
            or any(
                type(value) is not str or re.fullmatch(r"[0-9.]{1,64}", value) is None for value in platform.values()
            )
        ):
            raise ValueError("Invalid platform facts")
        if result["status"] == "refused" and result["reason"] != "none":
            raise Refused(result["reason"], {"assemblies": result["assemblies"]})
        if result["status"] != "verified" or result["reason"] != "none" or pinned != set(NUGET_HASHES):
            raise ValueError("Incomplete verifier")
        if result["cleanupConfirmed"] is not True or result["primaryErrorClass"] != "none":
            raise Refused("cleanup_failed")
        controls = result["controls"]
        if (
            type(controls) is not dict
            or set(controls) != set(CONTROL_FACTS)
            or any(
                type(controls[key]) is not type(value) or controls[key] != value for key, value in CONTROL_FACTS.items()
            )
        ):
            raise Refused("control_failed")
        policy = result["policy"]
        if (
            type(policy) is not dict
            or set(policy) != set(POLICY)
            or any(type(policy[key]) is not type(value) or policy[key] != value for key, value in POLICY.items())
        ):
            raise ValueError("Permissive policy")
        telemetry = result["telemetry"]
        if (
            type(telemetry) is not dict
            or set(telemetry) != {"beforeConstruction", "beforePackages", "after"}
            or telemetry["beforeConstruction"] is not True
            or telemetry["after"] is not True
            or type(telemetry["beforePackages"]) is not list
            or len(telemetry["beforePackages"]) != 3
            or any(value is not True for value in telemetry["beforePackages"])
        ):
            raise Refused("telemetry_service_present")
        closure = result["closure"]
        if (
            type(closure) is not dict
            or set(closure) != {"complete", "unloadedReferences", "scope"}
            or closure["complete"] is not True
            or type(closure["unloadedReferences"]) is not int
            or not 0 <= closure["unloadedReferences"] <= 512
            or closure["scope"] != "loaded-before-and-after-verification"
        ):
            raise Refused("dependency_unbound")
        packages = result["packages"]
        if type(packages) is not list or len(packages) != 3 or type(pins) is not tuple or len(pins) != 3:
            raise ValueError("Incomplete package inventory")
        for package, pin in zip(packages, pins, strict=True):
            if (
                type(package) is not dict
                or set(package)
                != {
                    "label",
                    "id",
                    "version",
                    "bytes",
                    "sha512",
                    "canVerify",
                    "signed",
                    "valid",
                    "providers",
                }
                or any(
                    type(package[key]) is not type(pin[key]) or package[key] != pin[key]
                    for key in ("label", "id", "version", "bytes", "sha512")
                )
                or any(package[key] is not True for key in ("canVerify", "signed", "valid"))
            ):
                raise Refused("package_mismatch")
            providers = package["providers"]
            if type(providers) is not list or len(providers) != 2:
                raise Refused("signature_rejected")
            for provider, kind in zip(providers, ("integrity", "trust"), strict=True):
                if (
                    type(provider) is not dict
                    or set(provider) != {"kind", "trust", "errors"}
                    or provider["kind"] != kind
                    or provider["trust"] != "Valid"
                    or type(provider["errors"]) is not int
                    or provider["errors"] != 0
                ):
                    raise Refused("signature_rejected")
        return result
    except Refused:
        raise
    except (ValueError, TypeError, KeyError, RecursionError, UnicodeError) as error:
        raise Refused("child_failed") from error


def retire_owned(process, deadline, now, expired):
    """Retire only the exact registered child, with no process-wide/global drain."""
    if process.poll() is not None:
        return True
    try:
        process.terminate()
        process.wait(timeout=min(0.5, seconds_left(deadline, now())))
    except (OSError, Refused, *expired):
        if process.poll() is not None:
            return True
        try:
            process.kill()
            process.wait(timeout=seconds_left(deadline, now()))
        except (OSError, Refused, *expired):
            return process.poll() is not None
    return process.poll() is not None


def bounded_process(arguments, payload, cwd, work_deadline, retirement_deadline, *, cap=MAX_OUTPUT, environment=None):
    """Hosted-only bounded pipes and retirement of this Popen object alone."""
    import os

    if not admitted(os.environ, sys.platform):
        raise Refused("platform_ineligible")
    import subprocess
    import threading

    process = None
    output, total, stderr_size = bytearray(), [0], [0]
    broken, lock = threading.Event(), threading.Lock()

    def read(stream, public_output):
        try:
            while block := stream.read(4096):
                with lock:
                    available = max(0, cap - total[0])
                    if public_output:
                        output.extend(block[:available])
                    else:
                        stderr_size[0] += len(block)
                    total[0] += len(block)
                    if total[0] > cap:
                        broken.set()
                if broken.is_set():
                    return
        except (OSError, ValueError):
            broken.set()

    def write():
        try:
            if process.stdin.write(payload) != len(payload):
                broken.set()
            process.stdin.flush()
        except (OSError, ValueError):
            broken.set()
        finally:
            try:
                process.stdin.close()
            except (OSError, ValueError):
                broken.set()

    started_workers = []
    retired, timed_out, cancelled = False, False, False
    try:
        process = subprocess.Popen(
            arguments,
            cwd=cwd,
            stdin=subprocess.PIPE if payload is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            env=environment,
        )
        workers = [
            threading.Thread(target=read, args=(process.stdout, True), daemon=True),
            threading.Thread(target=read, args=(process.stderr, False), daemon=True),
        ]
        if payload is not None:
            workers.append(threading.Thread(target=write, daemon=True))
        for worker in workers:
            worker.start()
            started_workers.append(worker)
        while process.poll() is None and not broken.is_set():
            if time.monotonic() >= work_deadline:
                timed_out = True
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        cancelled = True
    except (OSError, RuntimeError, ValueError, TypeError):
        broken.set()
    finally:
        retired = process is None or retire_owned(
            process, retirement_deadline, time.monotonic, (subprocess.TimeoutExpired,)
        )
        for worker in started_workers:
            worker.join(timeout=max(0, retirement_deadline - time.monotonic()))
        readers_done = all(not worker.is_alive() for worker in started_workers)
        if process is not None and retired and readers_done:
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        retired = retired and readers_done
    return {
        "code": None if process is None else process.poll(),
        "started": process is not None,
        "stdout": bytes(output),
        "stderrBytes": stderr_size[0],
        "retired": retired,
        "overflow": total[0] > cap,
        "ioFailed": broken.is_set() and total[0] <= cap,
        "timeout": timed_out,
        "cancelled": cancelled,
    }


def read_bounded(path, cap):
    """Bound filesystem reads before consuming any unreviewed trailing bytes."""
    with path.open("rb") as stream:
        value = stream.read(cap + 1)
    if len(value) > cap:
        raise Refused("source_mismatch")
    return value


def source_bindings(observer, native, git, environment, work_deadline, retirement_deadline):
    """Bind committed observer sources and immutable literal-only Native571 data."""

    def checked(arguments, root):
        captured = bounded_process(
            arguments, None, root, work_deadline, retirement_deadline, cap=262144, environment=environment
        )
        if captured["timeout"]:
            raise Refused("timeout")
        if captured["cancelled"]:
            raise KeyboardInterrupt
        if (
            captured["code"] != 0
            or not captured["retired"]
            or captured["overflow"]
            or captured["ioFailed"]
            or captured["stderrBytes"]
        ):
            raise Refused("source_mismatch")
        return captured["stdout"]

    for root, expected in ((observer, environment["GITHUB_SHA"]), (native, PIN_SOURCE)):
        if checked([git, "-C", str(root), "rev-parse", "HEAD"], root).strip() != expected.encode("ascii"):
            raise Refused("source_mismatch")
    hashes = {}
    for relative in SOURCE_PATHS:
        path = observer.joinpath(*relative.split("/"))
        source = read_bounded(path, 262144)
        committed = checked([git, "-C", str(observer), "show", f'{environment["GITHUB_SHA"]}:{relative}'], observer)
        if source != committed:
            raise Refused("source_mismatch")
        hashes[relative] = hashlib.sha256(source).hexdigest()
    pin_bytes = read_bounded(native.joinpath(*PIN_PATH.split("/")), 262144)
    return hashes, pins_from_source(pin_bytes)


def public_program(path, roots, name):
    """Admit only the host's explicit public Git/PowerShell executable paths."""
    value = Path(path)
    if (
        name not in {"git.exe", "pwsh.exe"}
        or value.name.lower() != name
        or not value.is_absolute()
        or not value.is_file()
        or value.stat().st_size > 100 * 1024**2
    ):
        raise Refused("prerequisite_missing")
    if not any(value.is_relative_to(root) for root in roots):
        raise Refused("prerequisite_missing")
    for ancestor in (value, *value.parents):
        if ancestor.is_symlink() or getattr(ancestor.lstat(), "st_file_attributes", 0) & 0x400:
            raise Refused("prerequisite_missing")
    return str(value)


def capsule(environment):
    """Only public tooling metadata; no private fixture or native admission flag."""
    observer = environment.get("GITHUB_SHA", "")
    return {
        "schema": "task155-managed-prerequisite-v1",
        "observer": observer if re.fullmatch(r"[0-9a-f]{40}", observer) else "unbound",
        "pinSource": PIN_SOURCE,
        "applicationReference": APPLICATION_SOURCE,
        "applicationExecuted": False,
        "diagnosticOnly": True,
        "publicToolingOnly": True,
        "completed": False,
        "signatureVerified": False,
        "compilerApproved": False,
        "p03Verified": False,
        "p1PrivacyVerified": False,
        "ordinaryEligible": False,
        "nativeAcceptance": False,
        "productionEnabled": False,
        "g1g2PublicContractClosed": False,
        "reason": "internal_error",
        "sourceIntact": False,
        "cleanupConfirmed": False,
        "childRetired": False,
        "verifierInvocations": 0,
        "packageManagerInvocations": 0,
        "compilerInvocations": 0,
        "targetExecutions": 0,
        "elapsedMilliseconds": 0,
        "sources": {},
        "assemblies": [],
        "packages": [],
        "policy": None,
        "telemetry": None,
        "closure": None,
        "controls": None,
        "platform": None,
        "toolHashes": {},
        "cryptoCachePolicy": "normal-public-platform-pki",
        "primaryErrorClass": "none",
    }


def main():
    """Hosted-only entry; local invocation refuses before any runtime imports."""
    import os

    environment = {key: os.environ[key] for key in ENV_KEYS if key in os.environ}
    receipt = capsule(environment)
    receipt["verifierDispatchAttempted"] = False
    if not admitted(environment, sys.platform):
        receipt["reason"] = "platform_ineligible"
        print(json.dumps(receipt, separators=(",", ":")))
        return 2
    import shutil
    import tempfile

    started = time.monotonic()
    work_deadline, retirement_deadline, hard_deadline = started + 174, started + 177, started + 180
    tooling, reply, interrupted = None, None, False
    owned_identity, verifier_attempted = None, False
    observer, native = Path(environment["TASK155_OBSERVER"]), Path(environment["TASK155_PIN_ROOT"])
    runner_temp = Path(environment["RUNNER_TEMP"])
    try:
        if not all(path.is_absolute() and path.is_dir() for path in (observer, native, runner_temp)):
            raise Refused("source_mismatch")
        roots = tuple(
            Path(environment[key])
            for key in ("PROGRAMFILES", "PROGRAMDATA", "RUNNER_TOOL_CACHE")
            if environment.get(key)
        )
        git = public_program(shutil.which("git") or "", roots, "git.exe")
        pwsh = public_program(environment.get("TASK155_PWSH", ""), roots, "pwsh.exe")
        environment["PSModulePath"] = str(Path(pwsh).parent / "Modules")
        source_hashes, pins = source_bindings(observer, native, git, environment, work_deadline, retirement_deadline)
        receipt["sources"] = source_hashes
        receipt["toolHashes"] = {
            name: hashlib.sha256(read_bounded(Path(path), 100 * 1024**2)).hexdigest()
            for name, path in (("git", git), ("pwsh", pwsh))
        }
        tooling = Path(tempfile.mkdtemp(prefix="task155-public-signatures-", dir=runner_temp))
        owned_stat = tooling.stat()
        owned_identity = (owned_stat.st_dev, owned_stat.st_ino)
        request = child_request(pins, str(tooling), min(177, seconds_left(work_deadline, time.monotonic())))
        verifier_attempted = True
        receipt["verifierDispatchAttempted"] = True
        receipt["verifierInvocations"] = None
        captured = bounded_process(
            [pwsh, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(observer / SOURCE_PATHS[1])],
            request,
            tooling,
            work_deadline,
            retirement_deadline,
            environment=environment,
        )
        receipt["verifierInvocations"] = int(captured["started"])
        receipt["childRetired"] = captured["retired"] is True
        if captured["cancelled"]:
            raise KeyboardInterrupt
        if captured["timeout"]:
            raise Refused("timeout")
        if captured["overflow"]:
            raise Refused("capture_overflow")
        if not captured["retired"] or captured["ioFailed"] or captured["stderrBytes"]:
            raise Refused("child_failed")
        reply = read_reply(captured["stdout"], pins)
        if captured["code"] != 0:
            raise Refused("child_failed")
        for relative, digest in source_hashes.items():
            if hashlib.sha256(read_bounded(observer / relative, 262144)).hexdigest() != digest:
                raise Refused("source_mismatch")
        if hashlib.sha256(read_bounded(native / PIN_PATH, 262144)).hexdigest() != PIN_HASH:
            raise Refused("source_mismatch")
        receipt["sourceIntact"] = True
        receipt["reason"] = "none"
    except Refused as error:
        receipt["reason"] = error.reason
        if error.observations:
            receipt["assemblies"] = error.observations["assemblies"]
    except KeyboardInterrupt:
        receipt["reason"], interrupted = "cancelled", True
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        receipt["reason"] = "internal_error"
    finally:
        if tooling is None:
            receipt["cleanupConfirmed"] = True
        elif not verifier_attempted or receipt["childRetired"] is True:
            try:
                if (
                    owned_identity is None
                    or tooling.is_symlink()
                    or getattr(tooling.lstat(), "st_file_attributes", 0) & 0x400
                ):
                    raise Refused("cleanup_failed")
                cleanup_stat = tooling.stat()
                if (cleanup_stat.st_dev, cleanup_stat.st_ino) != owned_identity:
                    raise Refused("cleanup_failed")
                shutil.rmtree(tooling)
                receipt["cleanupConfirmed"] = not tooling.exists()
            except (OSError, Refused):
                receipt["cleanupConfirmed"] = False
        receipt["primaryErrorClass"] = receipt["reason"]
        if not receipt["cleanupConfirmed"]:
            receipt["reason"] = "cleanup_failed"
        elapsed = time.monotonic() - started
        receipt["elapsedMilliseconds"] = int(elapsed * 1000)
        if elapsed >= 180:
            receipt["reason"] = "timeout"
        if reply is not None:
            for key in ("assemblies", "packages", "policy", "telemetry", "closure", "controls", "platform"):
                receipt[key] = reply[key]
        receipt["completed"] = receipt["signatureVerified"] = (
            receipt["reason"] == "none"
            and receipt["cleanupConfirmed"]
            and receipt["childRetired"]
            and receipt["sourceIntact"]
        )
    try:
        seconds_left(hard_deadline, time.monotonic())
        output = runner_temp / "task155-managed-signatures-report"
        output.mkdir(exist_ok=False)
        with (output / "capsule.json").open("xb") as stream:
            stream.write(json.dumps(receipt, separators=(",", ":")).encode("ascii"))
    except (OSError, ValueError, TypeError):
        receipt["reason"] = "cleanup_failed"
        receipt["completed"] = receipt["signatureVerified"] = False
    print(
        json.dumps(
            {key: receipt[key] for key in ("schema", "completed", "signatureVerified", "reason")}, separators=(",", ":")
        )
    )
    return 130 if interrupted else (0 if receipt["completed"] else 2)


if __name__ == "__main__":
    raise SystemExit(main())
