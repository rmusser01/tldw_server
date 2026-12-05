"""Finite hosted Task155 observer; importing it performs no native operation."""

import base64
import copy
import hashlib
import hmac
import json
import ntpath
import os
import re
import struct
import sys
from collections.abc import Mapping
from pathlib import Path

CASE_IDS = tuple(
    f"{family}{number:02}"
    for family, count in (("P", 4), ("A", 7), ("D", 8), ("R", 3), ("L", 4), ("T", 1))
    for number in range(1, count + 1)
)
ORDINARY_ONLY = frozenset(("D03", "D04", "D07", "D08", "R01", "R02", "R03"))
RAM_ONLY = frozenset(("A03", "A04", "A05", "A06", "A07"))
PHASES = ("setup", "call", "verify", "teardown")
OUTCOMES = frozenset(("PASS", "FAIL", "UNEXECUTED"))
REASONS = frozenset(
    (
        "ok",
        "ordinary_token_required",
        "missing_sdk",
        "source_mismatch",
        "privacy_refused",
        "unsupported_filesystem",
        "api_failure",
        "cleanup_failed",
        "timeout",
        "unknown_completion",
        "unsupported_tag",
        "unsafe_root",
        "dependency_failed",
        "abi_failed",
        "platform_ineligible",
        "internal_error",
        "publication_pending",
        "signature_unverified",
    )
)
FACT_KEYS = frozenset(
    (
        "diagnosticEligible",
        "ordinaryEligible",
        "sourceIntact",
        "cleanupConfirmed",
        "outputPrivate",
        "publicationVerified",
    )
)
BRANCH = "refs/heads/codex/uat390-391-controlled-qualification-20261203"
SOURCE_SHA = "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"
PACKAGE_VERSION = "10.0.28000.3231"
PACKAGES = (
    (
        "Microsoft.Windows.WDK.x64",
        114848074,
        "dp1i1AiT9xs/BQFVplByPRzlHQAH+185rebiX95HNVD6frDmK0jXxmZCmrkc07yLrhe27/mEIGSk/gZAi9tOVA==",
    ),
    (
        "Microsoft.Windows.SDK.CPP.x64",
        53027586,
        "yR1Qgu/gGVzTQNB4ai1gEWoV+xLVr7y4v/XimhYmd0HpCZx98kkXKYDr64v8fH/bnPHVyEdykLcHo7GJuPbTiw==",
    ),
    (
        "Microsoft.Windows.SDK.CPP",
        160860298,
        "9P8bGWfFpO2aAINCVrk7Wg4/KzX4BBSMbrgJSfIq1ida7pMdiA8x1IPvNKCxCg7VQfGqGy7Zz12wK+C3tC4c2w==",
    ),
)
SOURCE_PATHS = {
    "observer": "Helper_Scripts/ci/windows_anchored_contract_probe_task155.py",
    "controls": "Helper_Scripts/ci/test_windows_anchored_contract_probe_task155.py",
    "abi": "Helper_Scripts/ci/windows_anchored_contract_probe_task155_abi.cpp",
    "workflow": ".github/workflows/windows-anchored-contract-probe-task155.yml",
}


def build_capsule(rows, facts):
    """Build the closed finite result after validating its complete inventory."""
    if type(rows) is not list or len(rows) != 27:
        raise ValueError("Incomplete case inventory")
    if type(facts) is not dict or set(facts) != FACT_KEYS or any(type(value) is not bool for value in facts.values()):
        raise ValueError("Invalid guard facts")
    seen = set()
    for row in rows:
        if type(row) is not dict or set(row) != {"case", "outcome", "reason", "profile", "phases"}:
            raise ValueError("Invalid closed case fields")
        case = row["case"]
        if type(case) is not str or case not in CASE_IDS or case in seen:
            raise ValueError("Invalid case inventory")
        seen.add(case)
        if (
            any(type(row[key]) is not str for key in ("outcome", "reason", "profile"))
            or row["outcome"] not in OUTCOMES
            or row["reason"] not in REASONS
            or row["profile"] not in {"ordinary", "elevatedDiagnostic", "ram", "none"}
        ):
            raise ValueError("Invalid closed case category")
        if case in RAM_ONLY and row["outcome"] != "UNEXECUTED" and row["profile"] != "ram":
            raise ValueError("RAM control presented as native evidence")
        phases = row["phases"]
        if (
            type(phases) is not dict
            or set(phases) != set(PHASES)
            or any(type(value) is not str or value not in OUTCOMES for value in phases.values())
        ):
            raise ValueError("Invalid case phases")
        if row["outcome"] == "PASS" and (row["reason"] != "ok" or any(value != "PASS" for value in phases.values())):
            raise ValueError("Incomplete passed case")
        if not facts["ordinaryEligible"] and case in ORDINARY_ONLY:
            if row["outcome"] != "UNEXECUTED" or row["reason"] != "ordinary_token_required" or row["profile"] != "none":
                raise ValueError("Ordinary-only case was dispatched")
    return {
        "schema": "task155-v1",
        "diagnosticOnly": True,
        "nativeAcceptance": False,
        "productionEnabled": False,
        "g1g2PublicContractClosed": False,
        "qualified": all(facts.values()) and all(row["outcome"] == "PASS" for row in rows),
        "facts": dict(facts),
        "cases": copy.deepcopy(rows),
    }


def link_buffer(root, name, *, info_class=11, replace=False):
    """Build a basic no-replace hardlink request using the verified Win64 layout."""
    if type(root) is not int or not 0 < root < 2**64 - 1:
        raise ValueError("Invalid destination handle")
    if type(name) is not str or re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", name, re.ASCII) is None:
        raise ValueError("Invalid literal child")
    if re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])", name, re.ASCII):
        raise ValueError("Reserved literal child")
    if type(info_class) is not int or info_class != 11 or replace is not False:
        raise ValueError("Only basic no-replace links are admitted")
    encoded = name.encode("utf-16-le")
    value = bytearray(max(24, 20 + len(encoded)))
    struct.pack_into("<B7xQI", value, 0, 0, root, len(encoded))
    value[20 : 20 + len(encoded)] = encoded
    return bytes(value)


def create_options(kind, *, attributes=0x40):
    """Select only the two reviewed, separate native directory operations."""
    if type(attributes) is not int or attributes not in (0, 0x40):
        raise ValueError("Unlisted object attributes")
    if kind == "inspect":
        return 1, 0x00200020, attributes
    if kind == "create_directory":
        return 2, 0x21, attributes
    raise ValueError("Unlisted directory operation")


def completed(status, iosb_status):
    """Accept only observed synchronous success from both native status channels."""
    for value in (status, iosb_status):
        if type(value) is not int or not -(2**31) <= value < 2**32:
            raise ValueError("Invalid native status")
    return status == iosb_status == 0


def validate_private_policy(policy):
    """Validate classifications from the actual converted or held descriptor."""
    if type(policy) is not dict or set(policy) != {"ownerIsTokenUser", "daclPresent", "protected", "aces"}:
        raise ValueError("Invalid private descriptor fields")
    if any(policy[key] is not True for key in ("ownerIsTokenUser", "daclPresent", "protected")):
        raise ValueError("Private descriptor refused")
    aces = policy["aces"]
    if (
        type(aces) is not tuple
        or len(aces) != 2
        or any(
            type(ace) is not tuple
            or len(ace) != 4
            or type(ace[0]) is not str
            or any(type(value) is not int for value in ace[1:])
            for ace in aces
        )
        or set(aces) != {("tokenUser", 0x1F01FF, 0, 0), ("system", 0x1F01FF, 0, 0)}
    ):
        raise ValueError("Private descriptor grants refused")


def private_create(policy, operation):
    """Refuse an unsafe converted descriptor before the first create dispatch."""
    validate_private_policy(policy)
    return operation()


def token_eligibility(facts):
    """Classify diagnostic, ordinary and no-backup-bypass bootstrap eligibility."""
    keys = {"system", "effective", "elevated", "elevationType", "integrity", "administrators", "privileges"}
    if type(facts) is not dict or set(facts) != keys:
        raise ValueError("Invalid token classifications")
    if facts["system"] is not None and type(facts["system"]) is not bool:
        raise ValueError("Invalid system classification")
    if facts["elevated"] is not None and type(facts["elevated"]) is not bool:
        raise ValueError("Invalid elevation classification")
    choices = {
        "effective": ("PROCESS", "IMPERSONATED", "UNKNOWN"),
        "elevationType": ("DEFAULT", "FULL", "LIMITED", "UNKNOWN"),
        "integrity": ("LOW", "MEDIUM", "HIGH", "SYSTEM", "OTHER", "UNKNOWN"),
        "administrators": ("ABSENT", "DISABLED", "DENY_ONLY", "ENABLED", "UNKNOWN"),
    }
    if any(type(facts[key]) is not str or facts[key] not in values for key, values in choices.items()):
        raise ValueError("Invalid token category")
    privileges = facts["privileges"]
    names = {"backup", "restore", "takeOwnership", "debug", "manageVolume", "createSymlink"}
    if type(privileges) is not dict or set(privileges) != names:
        raise ValueError("Invalid privilege inventory")
    if any(
        type(value) is not str or value not in ("ABSENT", "DISABLED", "ENABLED", "UNKNOWN")
        for value in privileges.values()
    ):
        raise ValueError("Invalid privilege classification")
    diagnostic = (
        facts["system"] is False
        and facts["effective"] == "PROCESS"
        and type(facts["elevated"]) is bool
        and all(facts[key] != "UNKNOWN" for key in choices)
        and "UNKNOWN" not in privileges.values()
    )
    bootstrap = diagnostic and all(privileges[key] in ("ABSENT", "DISABLED") for key in ("backup", "restore"))
    ordinary = (
        bootstrap
        and facts["elevated"] is False
        and facts["integrity"] == "MEDIUM"
        and facts["administrators"] in ("ABSENT", "DENY_ONLY")
        and "ENABLED" not in privileges.values()
    )
    return diagnostic, ordinary, bootstrap


def creation_completed(status, iosb_status, information, *, create):
    """Distinguish exclusive creation from opening an existing object."""
    if type(information) is not int or not 0 <= information < 2**64 or type(create) is not bool:
        raise ValueError("Invalid completion information")
    return completed(status, iosb_status) and information == (2 if create else 1)


def admit_private_handle(policy, create, readback, close):
    """Require actual new-object owner/DACL readback before returning its handle."""
    handle = private_create(policy, create)
    try:
        validate_private_policy(readback(handle))
    except Exception as error:
        try:
            close(handle)
        except Exception as close_error:
            raise error from close_error
        raise
    return handle


class OwnedHandles:
    """Retire only registered handles once; unsuccessful closes stay unconfirmed."""

    def __init__(self):
        self.handles = set()
        self.uncertain = set()
        self.unconfirmed = 0
        self.inflight = False

    def add(self, handle):
        """Register one actual owned handle without narrowing its Win64 value."""
        if type(handle) is not int or not 0 < handle < 2**64 - 1 or handle in self.handles:
            raise ValueError("Invalid owned handle registration")
        self.handles.add(handle)

    def retire(self, handle, close):
        """Attempt only one close for a registered owned handle."""
        if self.inflight or type(handle) is not int or handle not in self.handles or handle in self.uncertain:
            raise ValueError("Unowned handle retirement")
        self.handles.remove(handle)
        try:
            result = close(handle)
        except Exception:
            self.unconfirmed += 1
            raise
        if result is not True:
            self.unconfirmed += 1
            return False
        return True

    def quarantine(self, handle):
        """Keep an in-flight handle alive for owned-process retirement only."""
        if type(handle) is not int or handle not in self.handles or handle in self.uncertain:
            raise ValueError("Invalid uncertain handle")
        self.uncertain.add(handle)
        self.unconfirmed += 1


def admitted(environment, platform_name, python_version, pointer_bits):
    """Refuse unsupported platform or provenance before loading a Windows library."""
    if (
        not isinstance(environment, Mapping)
        or platform_name != "win32"
        or python_version not in ((3, 12), (3, 13))
        or type(pointer_bits) is not int
        or pointer_bits != 64
    ):
        return False
    required = {
        "GITHUB_ACTIONS": "true",
        "RUNNER_OS": "Windows",
        "RUNNER_ARCH": "X64",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": BRANCH,
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_JOB": "probe",
        "GITHUB_REPOSITORY": "rmusser01/tldw_server",
    }
    if any(environment.get(key) != value for key, value in required.items()):
        return False
    head, run = environment.get("GITHUB_SHA"), environment.get("GITHUB_RUN_ID")
    return (
        type(head) is str
        and re.fullmatch(r"[0-9a-f]{40}", head, re.ASCII) is not None
        and type(run) is str
        and re.fullmatch(r"[1-9][0-9]{0,23}", run, re.ASCII) is not None
    )


def dependency_inputs(tooling_root, inherited):
    """Build fixed canonical public requests; select no package manager/provider."""
    if (
        type(tooling_root) is not str
        or len(tooling_root) > 220
        or re.fullmatch(r"[A-Za-z]:\\[A-Za-z0-9_ .\\-]+", tooling_root, re.ASCII) is None
    ):
        raise ValueError("Invalid public tooling root")
    if any(part in ("", ".", "..") or part[-1:] in (".", " ") for part in tooling_root[3:].split("\\")):
        raise ValueError("Invalid public tooling components")
    environment = {
        key: value
        for key, value in inherited.items()
        if key.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC"}
    }
    environment.update(TEMP=ntpath.join(tooling_root, "scratch"), TMP=ntpath.join(tooling_root, "scratch"))
    packages = []
    for name, size, digest in PACKAGES:
        lower = name.lower()
        url = f"https://api.nuget.org/v3-flatcontainer/{lower}/{PACKAGE_VERSION}/{lower}.{PACKAGE_VERSION}.nupkg"
        packages.append({"id": name, "version": PACKAGE_VERSION, "url": url, "size": size, "sha512": digest})
    return {"packages": packages, "environment": environment}


def verify_archive(stream, expected_size, expected_sha512):
    """Verify retained archive bytes before any SDK header or package use."""
    if type(expected_size) is not int or not 0 < expected_size <= 512 * 1024**2 or type(expected_sha512) is not str:
        raise ValueError("Invalid archive expectations")
    try:
        expected = base64.b64decode(expected_sha512, validate=True)
    except ValueError as error:
        raise ValueError("Invalid archive digest") from error
    if len(expected) != 64:
        raise ValueError("Invalid archive digest width")
    digest, count = hashlib.sha512(), 0
    while block := stream.read(65536):
        if type(block) is not bytes:
            raise ValueError("Invalid archive stream")
        count += len(block)
        if count > expected_size:
            raise ValueError("Archive size exceeded")
        digest.update(block)
    if count != expected_size or not hmac.compare_digest(digest.digest(), expected):
        raise ValueError("Archive identity mismatch")
    return True


def abi_inputs(compiler, source, include_roots, tooling_root):
    """Use two syntax-only invocations, each with isolated public and NT units."""
    paths = (compiler, source, tooling_root, *include_roots)
    if not 1 <= len(include_roots) <= 8:
        raise ValueError("Invalid include inventory")
    for path in paths:
        if (
            type(path) is not str
            or len(path) > 260
            or re.fullmatch(r"[A-Za-z]:\\[A-Za-z0-9_ .\\()\-]+", path, re.ASCII) is None
        ):
            raise ValueError("Invalid fixed compiler path")
        if any(part in ("", ".", "..") for part in path[3:].split("\\")):
            raise ValueError("Invalid fixed compiler components")
    if (
        ntpath.basename(compiler).lower() != "cl.exe"
        or ntpath.basename(source) != "windows_anchored_contract_probe_task155_abi.cpp"
    ):
        raise ValueError("Unreviewed compiler or ABI source")
    frozen_source = source.replace("\\", "/")
    wrappers = {
        "task155_public.cpp": f'#define TASK155_PUBLIC 1\n#include "{frozen_source}"\n',
        "task155_nt.cpp": f'#define TASK155_PUBLIC 0\n#include "{frozen_source}"\n',
    }
    common = [compiler, "/nologo", "/Zs", "/X", "/std:c++17", "/D_AMD64_", "/D_WIN32_WINNT=0x0A00"]
    includes = [f"/I{path}" for path in include_roots]
    units = [ntpath.join(tooling_root, name) for name in wrappers]
    commands = [common + [f"/DTASK155_EXPECT_NAME_OFFSET={offset}"] + includes + units for offset in (20, 21)]
    return {"commands": commands, "wrappers": wrappers}


def buffered_sid(buffer, base, pointer):
    """Copy only a complete SID inside its actual owned API output allocation."""
    if (
        type(buffer) is not bytes
        or len(buffer) > 65536
        or any(type(value) is not int or not 0 < value < 2**64 for value in (base, pointer))
    ):
        raise ValueError("Invalid owned token buffer")
    offset = pointer - base
    if not 0 <= offset <= len(buffer) - 8 or buffer[offset] != 1 or buffer[offset + 1] > 15:
        raise ValueError("Invalid SID location")
    length = 8 + 4 * buffer[offset + 1]
    if offset + length > len(buffer):
        raise ValueError("Truncated SID")
    return buffer[offset : offset + length]


def encode_result(packet, metadata, events):
    """Validate the complete publication boundary before encoding closed bytes."""
    if type(packet) is not dict or "cases" not in packet or "facts" not in packet:
        raise ValueError("Invalid capsule")
    if packet != build_capsule(packet["cases"], packet["facts"]):
        raise ValueError("Unexpected capsule fields or verdict")
    fields = {
        "applicationHead",
        "observerHead",
        "runId",
        "job",
        "attempt",
        "python",
        "build",
        "filesystem",
        "token",
        "hashes",
        "packages",
        "abi",
    }
    if type(metadata) is not dict or set(metadata) != fields:
        raise ValueError("Invalid metadata fields")
    for key in ("applicationHead", "observerHead"):
        value = metadata[key]
        if value is not None and (type(value) is not str or re.fullmatch(r"[0-9a-f]{40}", value, re.ASCII) is None):
            raise ValueError("Invalid source identity")
    if metadata["applicationHead"] not in (None, SOURCE_SHA) or metadata["job"] != "probe":
        raise ValueError("Unreviewed source or job")
    run = metadata["runId"]
    if run is not None and (type(run) is not str or re.fullmatch(r"[1-9][0-9]{0,23}", run, re.ASCII) is None):
        raise ValueError("Invalid run identity")
    if metadata["attempt"] is not None and (type(metadata["attempt"]) is not int or metadata["attempt"] != 1):
        raise ValueError("Invalid attempt")
    version = metadata["python"]
    if version is not None and (
        type(version) is not str or re.fullmatch(r"3\.(12|13)\.[0-9]{1,3}", version, re.ASCII) is None
    ):
        raise ValueError("Invalid Python identity")
    if metadata["build"] is not None and (type(metadata["build"]) is not int or not 0 < metadata["build"] < 1000000):
        raise ValueError("Invalid Windows build")
    if metadata["filesystem"] not in ("NTFS", "OTHER", "UNKNOWN"):
        raise ValueError("Invalid filesystem class")
    diagnostic, ordinary, _ = token_eligibility(metadata["token"])
    if (packet["facts"]["diagnosticEligible"] and not diagnostic) or (
        packet["facts"]["ordinaryEligible"] and not ordinary
    ):
        raise ValueError("Token evidence contradicts eligibility")
    hashes = metadata["hashes"]
    labels = {
        "observer",
        "controls",
        "abi",
        "workflow",
        "manifest",
        "compiler",
        "headers",
        "kernel32",
        "advapi32",
        "ntdll",
        "signatureVerifier",
        "git",
    }
    if type(hashes) is not dict or set(hashes) != labels:
        raise ValueError("Invalid hash manifest")
    if any(
        value is not None and (type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value, re.ASCII) is None)
        for value in hashes.values()
    ):
        raise ValueError("Invalid source digest")
    packages = metadata["packages"]
    if type(packages) is not dict or set(packages) != {"wdk", "sdk-x64", "sdk"}:
        raise ValueError("Invalid package manifest")
    for label, expected in zip(("wdk", "sdk-x64", "sdk"), PACKAGES):
        value = packages[label]
        if (
            type(value) is not dict
            or set(value) != {"verified", "canonicalBytes", "headersVerified", "signatureVerification", "size"}
            or any(type(value[key]) is not bool for key in ("verified", "canonicalBytes", "headersVerified"))
            or type(value["signatureVerification"]) is not str
            or value["signatureVerification"] not in OUTCOMES
        ):
            raise ValueError("Invalid package verification")
        size = value["size"]
        if size is not None and (type(size) is not int or not 0 <= size <= 512 * 1024**2):
            raise ValueError("Invalid package size")
        if (
            value["canonicalBytes"]
            and size != expected[1]
            or value["headersVerified"]
            and not value["canonicalBytes"]
            or value["verified"]
            and not (value["canonicalBytes"] and value["headersVerified"] and value["signatureVerification"] == "PASS")
        ):
            raise ValueError("Package verification contradicts size")
    abi = metadata["abi"]
    if (
        type(abi) is not dict
        or set(abi) != {"positive", "negative", "marker", "calls"}
        or type(abi["marker"]) is not bool
        or type(abi["calls"]) is not int
        or not 0 <= abi["calls"] <= 2
    ):
        raise ValueError("Invalid ABI observations")
    for key in ("positive", "negative"):
        value = abi[key]
        if value is not None and (type(value) is not int or not -(2**31) <= value < 2**32):
            raise ValueError("Invalid compiler result")
    abi_verified = abi["calls"] == 2 and abi["positive"] == 0 and abi["negative"] not in (None, 0) and abi["marker"]
    if packet["qualified"] and (
        metadata["filesystem"] != "NTFS"
        or not abi_verified
        or not all(value["verified"] for value in packages.values())
        or None in hashes.values()
    ):
        raise ValueError("Incomplete qualification evidence")
    apis = {
        "NtCreateFile",
        "NtSetInformationFile",
        "OpenProcessToken",
        "OpenThreadToken",
        "GetTokenInformation",
        "LookupPrivilegeValueW",
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        "GetSecurityDescriptorControl",
        "GetSecurityDescriptorDacl",
        "GetSecurityDescriptorOwner",
        "GetSecurityDescriptorLength",
        "IsValidSecurityDescriptor",
        "GetSecurityInfo",
        "CreateDirectoryW",
        "CreateFileW",
        "GetFileInformationByHandleEx",
        "GetFileType",
        "GetHandleInformation",
        "GetVolumeInformationByHandleW",
        "GetDriveTypeW",
        "GetFinalPathNameByHandleW",
        "GetModuleFileNameW",
        "ReadFile",
        "WriteFile",
        "SetFilePointerEx",
        "MoveFileExW",
        "CloseHandle",
        "LocalFree",
        "check",
        "compiler",
        "https",
        "archive",
        "git",
        "platform",
        "policy",
    }
    if type(events) is not list or len(events) > 1024:
        raise ValueError("Invalid receipt bound")
    for value in events:
        if type(value) is not dict or set(value) != {"case", "phase", "api", "status", "ok", "flag", "count"}:
            raise ValueError("Invalid receipt fields")
        if (
            any(type(value[key]) is not str for key in ("case", "phase", "api"))
            or value["case"] not in CASE_IDS
            or value["phase"] not in PHASES
            or value["api"] not in apis
        ):
            raise ValueError("Invalid receipt category")
        status, count = value["status"], value["count"]
        if status is not None and (type(status) is not int or not 0 <= status < 2**32):
            raise ValueError("Invalid receipt status")
        if type(value["ok"]) is not bool or (value["flag"] is not None and type(value["flag"]) is not bool):
            raise ValueError("Invalid receipt flag")
        if count is not None and (type(count) is not int or not 0 <= count <= 1024):
            raise ValueError("Invalid receipt count")
        if value["api"].startswith("Nt") and value["ok"] and status != 0:
            raise ValueError("Unconfirmed native completion")
    encoded = json.dumps(
        packet | {"metadata": metadata, "events": events}, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    if len(encoded) > 262144:
        raise ValueError("Capsule cap exceeded")
    return encoded


def validate_authority(policy):
    """Validate existing-root classifications without changing any descriptor."""
    if (
        type(policy) is not dict
        or set(policy) != {"owner", "daclPresent", "aces"}
        or policy["owner"] not in ("tokenUser", "system", "administrators")
        or policy["daclPresent"] is not True
    ):
        raise ValueError("Unsafe existing authority")
    aces = policy["aces"]
    if type(aces) is not tuple or not 1 <= len(aces) <= 128:
        raise ValueError("Unproved authority grants")
    # Generic write/all, ownership/DACL/delete, add-child/data and write metadata.
    writes = 0x500D0156
    for ace in aces:
        if (
            type(ace) is not tuple
            or len(ace) != 4
            or type(ace[0]) is not str
            or ace[0] not in ("tokenUser", "system", "administrators", "other")
            or any(type(value) is not int for value in ace[1:])
        ):
            raise ValueError("Invalid authority ACE")
        principal, mask, flags, kind = ace
        if not 0 <= mask < 2**32 or not 0 <= flags < 256 or kind not in (0, 1):
            raise ValueError("Unsupported authority ACE")
        if kind == 0 and principal == "other" and mask & writes:
            raise ValueError("Outside principal can change authority")


def case_limits():
    """Return the frozen per-case ceilings within the reviewed family budgets."""
    limits = {"P01": 10, "P02": 20, "P03": 180, "P04": 30, "T01": 100}
    limits.update({case: 10 if case in ("A01", "A02") else 5 for case in CASE_IDS if case.startswith("A")})
    limits.update({case: 20 for case in CASE_IDS if case.startswith("D")})
    limits.update({case: 40 for case in CASE_IDS if case.startswith("R")})
    limits.update({case: 30 for case in CASE_IDS if case.startswith("L")})
    return limits


def descriptor_policy(memory, base, owner, dacl, protected, token_sid, *, authority=False):
    """Classify actual API-owned descriptor bytes without publishing principals."""
    if type(protected) is not bool or type(authority) is not bool:
        raise ValueError("Invalid descriptor control")
    owner_sid = buffered_sid(memory, base, owner)
    principals = {
        token_sid: "tokenUser",
        b"\x01\x01\0\0\0\0\0\x05\x12\0\0\0": "system",
        b"\x01\x02\0\0\0\0\0\x05\x20\0\0\0\x20\x02\0\0": "administrators",
    }
    aces = []
    if dacl:
        offset = dacl - base
        if not 0 <= offset <= len(memory) - 8:
            raise ValueError("ACL outside owned descriptor")
        revision, reserved, length, count, reserved2 = struct.unpack_from("<BBHHH", memory, offset)
        if (
            revision not in (2, 4)
            or reserved
            or reserved2
            or length < 8
            or offset + length > len(memory)
            or count > 128
        ):
            raise ValueError("Invalid ACL bounds")
        cursor = offset + 8
        for _ in range(count):
            if cursor + 8 > offset + length:
                raise ValueError("Truncated ACE")
            kind, flags, size, mask = struct.unpack_from("<BBHI", memory, cursor)
            if kind not in (0, 1) or size < 16 or cursor + size > offset + length:
                raise ValueError("Unsupported ACE")
            sid = buffered_sid(memory, base, base + cursor + 8)
            if size != 8 + len(sid):
                raise ValueError("Ambiguous ACE length")
            aces.append((principals.get(sid, "other"), mask, flags, kind))
            cursor += size
        if cursor != offset + length:
            raise ValueError("Unparsed ACL bytes")
    if authority:
        return {"owner": principals.get(owner_sid, "other"), "daclPresent": bool(dacl), "aces": tuple(aces)}
    return {
        "ownerIsTokenUser": owner_sid == token_sid,
        "daclPresent": bool(dacl),
        "protected": protected,
        "aces": tuple(aces),
    }


def sid_string(sid):
    """Build only an in-RAM SDDL principal from a validated token SID."""
    if buffered_sid(sid, 1, 1) != sid:
        raise ValueError("Invalid SDDL principal")
    authority = int.from_bytes(sid[2:8], "big")
    if authority >= 2**32:
        raise ValueError("Unsupported SDDL authority")
    values = struct.unpack_from(f"<{sid[1]}I", sid, 8)
    return "S-1-" + str(authority) + "".join(f"-{value}" for value in values)


def admit_directory(observed, expected, operation):
    """Validate current same-object directory/no-reparse facts before dispatch."""
    if (
        type(observed) is not dict
        or type(expected) is not bytes
        or len(expected) != 24
        or observed.get("identity") != expected
        or observed.get("directory") is not True
        or type(observed.get("attributes")) is not int
        or observed["attributes"] & 0x400
        or observed.get("tag") != 0
    ):
        raise ValueError("Directory admission refused")
    return operation()


def volume_policy(drive_kind, filesystem, flags):
    """Admit only actual local NTFS handle facts with ACL/hardlink capabilities."""
    if (
        type(drive_kind) is not int
        or drive_kind != 3
        or type(filesystem) is not str
        or filesystem != "NTFS"
        or type(flags) is not int
        or not 0 <= flags < 2**32
        or flags & 0x00400008 != 0x00400008
    ):
        raise ValueError("Unsupported held volume")


def download_response(status, url, length, encoding, expected):
    """Require the exact HTTPS response before any public package body is saved."""
    if (
        type(status) is not int
        or status != 200
        or type(url) is not str
        or url != expected["url"]
        or type(length) is not str
        or re.fullmatch(r"[1-9][0-9]{0,8}", length, re.ASCII) is None
        or int(length) != expected["size"]
        or encoding not in (None, "identity")
    ):
        raise ValueError("Unreviewed package response")


def feed_base(document):
    """Require official dynamic PackageBaseAddress discovery to match frozen URLs."""
    if (
        type(document) is not dict
        or document.get("version") != "3.0.0"
        or type(document.get("resources")) is not list
        or len(document["resources"]) > 256
    ):
        raise ValueError("Invalid official feed index")
    matches = [
        value
        for value in document["resources"]
        if type(value) is dict and value.get("@type") == "PackageBaseAddress/3.0.0"
    ]
    if len(matches) != 1 or matches[0].get("@id") != "https://api.nuget.org/v3-flatcontainer/":
        raise ValueError("Unreviewed package base address")
    return "https://api.nuget.org/v3-flatcontainer/"


def header_member(name, size, attributes):
    """Select only bounded literal include-tree members from a pinned archive."""
    if (
        type(name) is not str
        or type(size) is not int
        or not 0 <= size < 2**64
        or type(attributes) is not int
        or (attributes >> 16) & 0o170000 == 0o120000
    ):
        raise ValueError("Invalid package member")
    parts = name.split("/")
    for part in parts:
        if (
            not part
            or part in (".", "..")
            or part[-1] in ". "
            or any(character in part for character in ":\\\0")
            or re.fullmatch(r"[A-Za-z0-9_. -]+", part, re.ASCII) is None
            or re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part, re.IGNORECASE | re.ASCII)
        ):
            raise ValueError("Unsafe package member component")
    if "include" not in [part.lower() for part in parts] or ntpath.splitext(name)[1].lower() not in (
        ".h",
        ".hpp",
        ".inl",
        ".inc",
        ".ver",
    ):
        return None
    if size > 16 * 1024**2:
        raise ValueError("Oversized selected header")
    return tuple(parts)


def package_signatures_verified(packages):
    """Canonical metadata hashes never replace mandatory signature verification."""
    return (
        type(packages) is dict
        and set(packages) == {"wdk", "sdk-x64", "sdk"}
        and all(
            type(value) is dict
            and value.get("verified") is True
            and value.get("canonicalBytes") is True
            and value.get("headersVerified") is True
            and value.get("signatureVerification") == "PASS"
            for value in packages.values()
        )
    )


def admit_compilation(packages, operation):
    """Hold actual compiler dispatch until mandatory signature proof exists."""
    if not package_signatures_verified(packages):
        raise Refused("signature_unverified")
    return operation()


def worker_completed(code, stopped, reason, streams_retired, broken):
    """Credit only a normal owned exit with every private-pipe guard observed."""
    return (
        type(code) is int
        and code == 0
        and stopped is False
        and reason is None
        and streams_retired is True
        and broken is False
    )


class CaseProgress:
    """Enforce the complete one-pass native inventory before a ready receipt."""

    def __init__(self):
        self.expected = tuple(case for case in CASE_IDS if case != "P01" and case not in RAM_ONLY)
        self.current, self.position, self.completed, self.terminal = None, 0, set(), False

    def begin(self, case):
        if (
            self.terminal
            or self.position >= len(self.expected)
            or type(case) is not str
            or case != self.expected[self.position]
            or self.current is not None
            and self.current not in self.completed
        ):
            raise ValueError("Skipped or unfinished native case")
        self.current, self.position = case, self.position + 1

    def row(self, case):
        if type(case) is not str or self.terminal or case != self.current or case in self.completed or case == "T01":
            raise ValueError("Duplicate or unexpected native result")
        self.completed.add(case)

    def ready(self):
        if (
            self.terminal
            or self.current != "T01"
            or self.position != len(self.expected)
            or len(self.completed) != len(self.expected) - 1
        ):
            raise ValueError("Incomplete native inventory")
        self.terminal = True
        return True


def ram_policy_case(case):
    """Exercise the real precreate policy path without constructing an OS object."""
    changes = {
        "A03": {"daclPresent": False},
        "A04": {"protected": False},
        "A05": {"aces": (("everyone", 0x1F01FF, 0, 0),)},
        "A06": {"aces": (("other", 0x1F01FF, 0, 0),)},
        "A07": {
            "aces": (("tokenUser", 0x1F01FF, 0, 0), ("system", 0x1F01FF, 0, 0), ("administrators", 0x1F01FF, 0, 0))
        },
    }
    if type(case) is not str or case not in changes:
        raise ValueError("Unknown RAM case")
    policy = {
        "ownerIsTokenUser": True,
        "daclPresent": True,
        "protected": True,
        "aces": (("tokenUser", 0x1F01FF, 0, 0), ("system", 0x1F01FF, 0, 0)),
    } | changes[case]
    calls = []
    try:
        private_create(policy, lambda: calls.append(True))
    except ValueError:
        if not calls:
            return case_row(case, "PASS", "ok", "ram")
    return case_row(case, "FAIL", "internal_error", "ram")


def case_row(case, outcome, reason, profile="none", phases=None):
    """Represent all four phases explicitly, including unexecuted prerequisites."""
    return {
        "case": case,
        "outcome": outcome,
        "reason": reason,
        "profile": profile,
        "phases": dict(phases) if phases is not None else dict.fromkeys(PHASES, outcome),
    }


class Refused(Exception):
    """A fixed category, never a native path, principal or exception string."""

    def __init__(self, reason):
        if type(reason) is not str or reason not in REASONS:
            raise ValueError("Invalid refusal category")
        self.reason = reason
        super().__init__(reason)


class Uncertain(Refused):
    """Keep in-flight native buffers/handles until the owned child is retired."""

    def __init__(self):
        super().__init__("unknown_completion")


class WindowsApi:
    """Hosted-only public bindings; NT bindings remain behind actual P03 proof."""

    def __init__(self, emit):
        if not admitted(os.environ, sys.platform, sys.version_info[:2], struct.calcsize("P") * 8):
            raise Refused("platform_ineligible")
        # Deliberately inside the admitted hosted entry, never module import/tests.
        import ctypes
        from types import SimpleNamespace

        self.c, self.emit = ctypes, emit
        self.owned, self.keepalive = OwnedHandles(), []
        self.case, self.phase = "P02", "call"
        self.nt_ready = False
        self.inflight = False
        u16, u32, i32, ptr = ctypes.c_uint16, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p
        self.u16, self.u32, self.i32, self.ptr = u16, u32, i32, ptr

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("length", u32), ("descriptor", ptr), ("inherit", i32)]

        class UnicodeString(ctypes.Structure):
            _fields_ = [("length", u16), ("maximum", u16), ("buffer", ptr)]

        class ObjectAttributes(ctypes.Structure):
            _fields_ = [
                ("length", u32),
                ("root", ptr),
                ("name", ptr),
                ("attributes", u32),
                ("descriptor", ptr),
                ("qos", ptr),
            ]

        class IoStatus(ctypes.Union):
            _fields_ = [("status", i32), ("pointer", ptr)]

        class IoStatusBlock(ctypes.Structure):
            _fields_ = [("result", IoStatus), ("information", ctypes.c_uint64)]

        self.types = SimpleNamespace(sa=SecurityAttributes, us=UnicodeString, oa=ObjectAttributes, iosb=IoStatusBlock)
        # Fixed system32 search. No package library, arbitrary DLL or host loader setting.
        self.kernel = ctypes.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)
        self.advapi = ctypes.WinDLL("advapi32.dll", use_last_error=True, winmode=0x800)

        def bind(library, name, arguments, result):
            function = getattr(library, name)
            function.argtypes, function.restype = arguments, result
            return function

        self.bind = bind
        pp, pu = ctypes.POINTER(ptr), ctypes.POINTER(u32)
        wide = ctypes.c_wchar_p
        public = {
            "GetCurrentProcess": ([], ptr),
            "GetCurrentThread": ([], ptr),
            "CloseHandle": ([ptr], i32),
            "LocalFree": ([ptr], ptr),
            "GetHandleInformation": ([ptr, pu], i32),
            "GetFileType": ([ptr], u32),
            "GetFileInformationByHandleEx": ([ptr, u32, ptr, u32], i32),
            "CreateDirectoryW": ([wide, ctypes.POINTER(SecurityAttributes)], i32),
            "CreateFileW": ([wide, u32, u32, ctypes.POINTER(SecurityAttributes), u32, u32, ptr], ptr),
            "GetDriveTypeW": ([wide], u32),
            "GetVolumeInformationByHandleW": ([ptr, wide, u32, pu, pu, pu, wide, u32], i32),
            "GetModuleFileNameW": ([ptr, wide, u32], u32),
            "GetFinalPathNameByHandleW": ([ptr, wide, u32, u32], u32),
            "MoveFileExW": ([wide, wide, u32], i32),
            "ReadFile": ([ptr, ptr, u32, pu, ptr], i32),
            "WriteFile": ([ptr, ptr, u32, pu, ptr], i32),
            "SetFilePointerEx": ([ptr, ctypes.c_int64, ptr, u32], i32),
        }
        security = {
            "OpenProcessToken": ([ptr, u32, pp], i32),
            "OpenThreadToken": ([ptr, u32, i32, pp], i32),
            "GetTokenInformation": ([ptr, u32, ptr, u32, pu], i32),
            "LookupPrivilegeValueW": ([wide, wide, ptr], i32),
            "ConvertStringSecurityDescriptorToSecurityDescriptorW": ([wide, u32, pp, pu], i32),
            "GetSecurityDescriptorControl": ([ptr, ctypes.POINTER(u16), pu], i32),
            "GetSecurityDescriptorOwner": ([ptr, pp, ctypes.POINTER(i32)], i32),
            "GetSecurityDescriptorDacl": ([ptr, ctypes.POINTER(i32), pp, ctypes.POINTER(i32)], i32),
            "GetSecurityDescriptorLength": ([ptr], u32),
            "IsValidSecurityDescriptor": ([ptr], i32),
            "GetSecurityInfo": ([ptr, u32, u32, pp, pp, pp, pp, pp], u32),
        }
        for name, (arguments, result) in public.items():
            setattr(self, name, bind(self.kernel, name, arguments, result))
        for name, (arguments, result) in security.items():
            setattr(self, name, bind(self.advapi, name, arguments, result))
        self.token_sid = None
        self.descriptor, self.policy = None, None

    def event(self, api, status, ok, *, flag=None, count=None):
        """Emit only closed API/status/relationship facts."""
        self.emit(
            {
                "case": self.case,
                "phase": self.phase,
                "api": api,
                "status": status,
                "ok": bool(ok),
                "flag": flag,
                "count": count,
            }
        )

    def boolean(self, result, api):
        ok = bool(result)
        self.event(api, 0 if ok else self.c.get_last_error() & 0xFFFFFFFF, ok)
        if not ok:
            raise Refused("api_failure")

    def close(self, handle):
        """Close a registered owned handle once, preserving failure accounting."""

        def close_one(value):
            ok = bool(self.CloseHandle(value))
            self.event("CloseHandle", 0 if ok else self.c.get_last_error() & 0xFFFFFFFF, ok)
            return ok

        if not self.owned.retire(handle, close_one):
            raise Refused("cleanup_failed")

    def free(self, pointer):
        """Retire exactly the documented LocalAlloc-owned descriptor allocation."""
        result = self.LocalFree(pointer)
        self.event("LocalFree", 0 if result is None else self.c.get_last_error() & 0xFFFFFFFF, result is None)
        if result is not None:
            raise Refused("cleanup_failed")

    def token_buffer(self, handle, information):
        c, size = self.c, self.u32()
        first = self.GetTokenInformation(handle, information, None, 0, c.byref(size))
        if first or c.get_last_error() != 122 or not 1 <= size.value <= 65536:
            raise Refused("privacy_refused")
        allocation = c.create_string_buffer(size.value)
        actual = self.u32(size.value)
        self.boolean(
            self.GetTokenInformation(handle, information, allocation, size.value, c.byref(actual)),
            "GetTokenInformation",
        )
        if not 1 <= actual.value <= size.value:
            raise Refused("privacy_refused")
        return bytes(allocation.raw[: actual.value]), c.addressof(allocation)

    def token(self):
        """Observe unchanged actual token facts; do not adjust or impersonate."""
        c, handle, thread = self.c, self.ptr(), self.ptr()
        self.boolean(self.OpenProcessToken(self.GetCurrentProcess(), 8, c.byref(handle)), "OpenProcessToken")
        self.owned.add(handle.value)
        try:
            data, base = self.token_buffer(handle.value, 1)
            if len(data) < 16:
                raise Refused("privacy_refused")
            user = buffered_sid(data, base, struct.unpack_from("<Q", data)[0])
            effective = "PROCESS"
            ok = self.OpenThreadToken(self.GetCurrentThread(), 8, 1, c.byref(thread))
            if ok:
                self.owned.add(thread.value)
                effective = "IMPERSONATED"
                self.close(thread.value)
                self.event("OpenThreadToken", 0, True, flag=False)
            elif c.get_last_error() != 1008:
                self.event("OpenThreadToken", c.get_last_error() & 0xFFFFFFFF, False)
                raise Refused("privacy_refused")
            else:
                self.event("OpenThreadToken", 1008, False, flag=True)

            def scalar(kind):
                value, _ = self.token_buffer(handle.value, kind)
                if len(value) != 4:
                    raise Refused("privacy_refused")
                return struct.unpack("<I", value)[0]

            elevated, elevation_type = scalar(20), scalar(18)
            if elevated not in (0, 1) or elevation_type not in (1, 2, 3):
                raise Refused("privacy_refused")
            data, base = self.token_buffer(handle.value, 25)
            integrity_sid = buffered_sid(data, base, struct.unpack_from("<Q", data)[0])
            if len(integrity_sid) != 12 or integrity_sid[:8] != b"\x01\x01\0\0\0\0\0\x10":
                raise Refused("privacy_refused")
            integrity = {0x1000: "LOW", 0x2000: "MEDIUM", 0x3000: "HIGH", 0x4000: "SYSTEM"}.get(
                struct.unpack_from("<I", integrity_sid, 8)[0], "OTHER"
            )
            data, base = self.token_buffer(handle.value, 2)
            count = struct.unpack_from("<I", data)[0]
            if count > 128 or 8 + count * 16 > len(data):
                raise Refused("privacy_refused")
            administrators = "ABSENT"
            admin_sid = b"\x01\x02\0\0\0\0\0\x05\x20\0\0\0\x20\x02\0\0"
            for index in range(count):
                pointer, attributes = struct.unpack_from("<QI", data, 8 + index * 16)
                if buffered_sid(data, base, pointer) == admin_sid:
                    if administrators != "ABSENT":
                        raise Refused("privacy_refused")
                    administrators = "DENY_ONLY" if attributes & 0x10 else "ENABLED" if attributes & 4 else "DISABLED"
            data, _ = self.token_buffer(handle.value, 3)
            count = struct.unpack_from("<I", data)[0]
            if count > 128 or 4 + count * 12 > len(data):
                raise Refused("privacy_refused")
            privileges = {}
            for label, name in (
                ("backup", "SeBackupPrivilege"),
                ("restore", "SeRestorePrivilege"),
                ("takeOwnership", "SeTakeOwnershipPrivilege"),
                ("debug", "SeDebugPrivilege"),
                ("manageVolume", "SeManageVolumePrivilege"),
                ("createSymlink", "SeCreateSymbolicLinkPrivilege"),
            ):
                luid = c.create_string_buffer(8)
                self.boolean(self.LookupPrivilegeValueW(None, name, luid), "LookupPrivilegeValueW")
                found = [
                    attributes
                    for low, high, attributes in struct.iter_unpack("<IiI", data[4 : 4 + count * 12])
                    if struct.pack("<Ii", low, high) == luid.raw[:8]
                ]
                if len(found) > 1:
                    raise Refused("privacy_refused")
                privileges[label] = "ABSENT" if not found else "ENABLED" if found[0] & 2 else "DISABLED"
            facts = {
                "system": user == b"\x01\x01\0\0\0\0\0\x05\x12\0\0\0",
                "effective": effective,
                "elevated": bool(elevated),
                "elevationType": {1: "DEFAULT", 2: "FULL", 3: "LIMITED"}[elevation_type],
                "integrity": integrity,
                "administrators": administrators,
                "privileges": privileges,
            }
            token_eligibility(facts)
            self.token_sid = user
            return facts
        finally:
            self.close(handle.value)

    def descriptor_view(self, pointer, *, authority=False):
        """Bound every SID/ACE read to the actual API-owned descriptor allocation."""
        c, control, revision = self.c, self.u16(), self.u32()
        self.boolean(self.IsValidSecurityDescriptor(pointer), "IsValidSecurityDescriptor")
        self.boolean(
            self.GetSecurityDescriptorControl(pointer, c.byref(control), c.byref(revision)),
            "GetSecurityDescriptorControl",
        )
        # Self-relative API allocation; absolute descriptors have disjoint buffers.
        if not control.value & 0x8000 or revision.value != 1:
            raise Refused("privacy_refused")
        size = self.GetSecurityDescriptorLength(pointer)
        if not 20 <= size <= 65536:
            raise Refused("privacy_refused")
        owner, dacl, present, defaulted = self.ptr(), self.ptr(), self.i32(), self.i32()
        self.boolean(
            self.GetSecurityDescriptorOwner(pointer, c.byref(owner), c.byref(defaulted)), "GetSecurityDescriptorOwner"
        )
        self.boolean(
            self.GetSecurityDescriptorDacl(pointer, c.byref(present), c.byref(dacl), c.byref(defaulted)),
            "GetSecurityDescriptorDacl",
        )
        memory = c.string_at(pointer, size)
        return descriptor_policy(
            memory,
            pointer,
            owner.value or 0,
            dacl.value if present.value and dacl.value else 0,
            bool(control.value & 0x1000),
            self.token_sid,
            authority=authority,
        )

    def make_descriptor(self):
        """Create explicit TokenUser owner/P1 DACL in RAM; no existing ACL edit."""
        if self.token_sid is None:
            raise Refused("privacy_refused")
        user = sid_string(self.token_sid)
        descriptor, length = self.ptr(), self.u32()
        self.boolean(
            self.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                f"O:{user}D:P(A;;FA;;;{user})(A;;FA;;;SY)", 1, self.c.byref(descriptor), self.c.byref(length)
            ),
            "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        )
        try:
            policy = self.descriptor_view(descriptor.value)
            validate_private_policy(policy)
        except Exception:
            self.free(descriptor.value)
            raise
        self.descriptor, self.policy = descriptor.value, policy

    def security(self, handle, *, authority=False):
        """Read owner/DACL by held handle, freeing only the returned copy."""
        descriptor, owner, dacl = self.ptr(), self.ptr(), self.ptr()
        status = self.GetSecurityInfo(
            handle, 1, 5, self.c.byref(owner), None, self.c.byref(dacl), None, self.c.byref(descriptor)
        )
        self.event("GetSecurityInfo", status, status == 0)
        if status != 0 or descriptor.value is None:
            raise Refused("privacy_refused")
        try:
            return self.descriptor_view(descriptor.value, authority=authority)
        finally:
            self.free(descriptor.value)

    def inspect(self, handle, *, directory=None, allow_tag=False):
        """Observe full identity, disk type, noninheritance and actual reparse tag."""
        flags = self.u32()
        self.boolean(self.GetHandleInformation(handle, self.c.byref(flags)), "GetHandleInformation")
        self.event("check", None, not bool(flags.value & 1), flag=not bool(flags.value & 1))
        if flags.value & 1 or self.GetFileType(handle) != 1:
            raise Refused("unsafe_root")
        tag, identity = self.c.create_string_buffer(8), self.c.create_string_buffer(24)
        self.boolean(self.GetFileInformationByHandleEx(handle, 9, tag, 8), "GetFileInformationByHandleEx")
        self.boolean(self.GetFileInformationByHandleEx(handle, 18, identity, 24), "GetFileInformationByHandleEx")
        attributes, reparse = struct.unpack("<II", tag.raw)
        is_directory = bool(attributes & 0x10)
        if directory is not None and is_directory != directory:
            raise Refused("unsafe_root")
        if not allow_tag and (attributes & 0x400 or reparse):
            raise Refused("unsafe_root")
        return {"identity": identity.raw, "directory": is_directory, "attributes": attributes, "tag": reparse}

    def win_open_directory(self, path, *, access=0x120080, share=1):
        """Public directory-open-only BACKUP_SEMANTICS, without bypass privileges."""
        handle = self.CreateFileW(path, access, share, None, 3, 0x02200000, None)
        ok = handle not in (None, 2**64 - 1)
        self.event("CreateFileW", 0 if ok else self.c.get_last_error() & 0xFFFFFFFF, ok)
        if not ok:
            raise Refused("unsafe_root")
        self.owned.add(handle)
        return handle

    def bootstrap_directory(self, authority, parent, name):
        """Exclusive public bootstrap with explicit owner/P1 at creation, then readback."""
        link_buffer(parent, name)
        path = ntpath.join(authority, name)
        sa = self.types.sa(self.c.sizeof(self.types.sa), self.descriptor, 0)

        def create_handle():
            self.boolean(self.CreateDirectoryW(path, self.c.byref(sa)), "CreateDirectoryW")
            self.unsafe_new = True
            return self.win_open_directory(path, access=0x1300A7, share=7)

        win_handle = admit_private_handle(self.policy, create_handle, self.security, self.close)
        try:
            first = self.inspect(win_handle, directory=True)
            status, native = self.native_open(None, path, directory=True, access=0x1300A7, absolute=True)
            if status != 0 or native is None or native["identity"] != first["identity"]:
                raise Refused("unsafe_root")
            validate_private_policy(self.security(native["handle"]))
            native.update(parent=parent, name=name)
            self.entries.append(native)
            self.unsafe_new = False
            return native
        finally:
            self.close(win_handle)

    def bootstrap(self, runner_temp, fixture_name, report_name, token):
        """Keep the original RUNNER_TEMP authority; NTFS or explicit refusal only."""
        if not token_eligibility(token)[2]:
            raise Refused("privacy_refused")
        dependency_inputs(runner_temp, {})  # Local drive, literal components; no alias/UNC fallback.
        drive_kind = self.GetDriveTypeW(runner_temp[:3])
        if drive_kind != 3:
            raise Refused("unsupported_filesystem")
        # Source-reviewed directory-open-only Win32 flag, absent/disabled bypass privileges.
        authority_win = self.win_open_directory(runner_temp)
        self.authority_handles = [authority_win]
        first = self.inspect(authority_win, directory=True)
        filesystem, volume_flags = self.c.create_unicode_buffer(32), self.u32()
        self.boolean(
            self.GetVolumeInformationByHandleW(
                authority_win, None, 0, None, None, self.c.byref(volume_flags), filesystem, 32
            ),
            "GetVolumeInformationByHandleW",
        )
        self.filesystem = "NTFS" if filesystem.value == "NTFS" else "OTHER"
        try:
            volume_policy(drive_kind, filesystem.value, volume_flags.value)
        except ValueError as error:
            raise Refused("unsupported_filesystem") from error
        canonical = self.c.create_unicode_buffer(1024)
        count = self.GetFinalPathNameByHandleW(authority_win, canonical, 1024, 0)
        if not 0 < count < 1024 or ntpath.normcase(canonical.value) != ntpath.normcase("\\\\?\\" + runner_temp):
            raise Refused("unsafe_root")
        validate_authority(self.security(authority_win, authority=True))
        self.make_descriptor()
        status, authority = self.native_open(None, runner_temp, absolute=True, directory=True)
        if status != 0 or authority is None or authority["identity"] != first["identity"]:
            raise Refused("unsafe_root")
        self.authority_handles.append(authority["handle"])
        fixture = self.bootstrap_directory(runner_temp, authority["handle"], fixture_name)
        report = self.bootstrap_directory(runner_temp, authority["handle"], report_name)
        report["retained"] = True
        # Reobserve the actual runner-temp name while both readonly handles remain held.
        check = self.win_open_directory(runner_temp)
        try:
            if self.inspect(check, directory=True)["identity"] != first["identity"]:
                raise Refused("unsafe_root")
        finally:
            self.close(check)
        return fixture, report

    def enable_nt(self, proof):
        """Require actual hosted SDK positive/negative proof before native binding."""
        if (
            proof != {"positive": 0, "negative": proof.get("negative"), "marker": True, "calls": 2}
            or type(proof["negative"]) is not int
            or proof["negative"] == 0
        ):
            raise Refused("abi_failed")
        c, t = self.c, self.types
        mirrors = (
            c.sizeof(self.ptr),
            c.sizeof(c.c_wchar),
            c.sizeof(t.sa),
            t.sa.descriptor.offset,
            t.sa.inherit.offset,
            c.sizeof(t.us),
            t.us.buffer.offset,
            c.sizeof(t.oa),
            t.oa.root.offset,
            t.oa.name.offset,
            t.oa.attributes.offset,
            t.oa.descriptor.offset,
            c.sizeof(t.iosb),
            t.iosb.information.offset,
        )
        if mirrors != (8, 2, 24, 8, 16, 16, 8, 48, 8, 16, 24, 32, 16, 8):
            raise Refused("abi_failed")
        self.nt = c.WinDLL("ntdll.dll", use_last_error=True, winmode=0x800)
        self.NtCreateFile = self.bind(
            self.nt,
            "NtCreateFile",
            [
                c.POINTER(self.ptr),
                self.u32,
                c.POINTER(t.oa),
                c.POINTER(t.iosb),
                self.ptr,
                self.u32,
                self.u32,
                self.u32,
                self.u32,
                self.ptr,
                self.u32,
            ],
            self.i32,
        )
        self.NtSetInformationFile = self.bind(
            self.nt, "NtSetInformationFile", [self.ptr, c.POINTER(t.iosb), self.ptr, self.u32, self.u32], self.i32
        )
        self.nt_ready = True
        self.entries, self.unsafe_new = [], False

    def pending(self, buffers, handle=None):
        """Never release referenced memory/handles while native completion is unknown."""
        self.inflight = True
        self.owned.inflight = True
        self.keepalive.extend(buffers)
        if type(handle) is int and 0 < handle < 2**64 - 1:
            if handle not in self.owned.handles:
                self.owned.add(handle)
            if handle not in self.owned.uncertain:
                self.owned.quarantine(handle)
        raise Uncertain()

    def native_open(self, parent, name, *, create=False, directory=None, share=7, access=None, absolute=False):
        """Only fixed exclusive-create or existing untyped/no-follow inspection."""
        if not self.nt_ready:
            raise Refused("abi_failed")
        if not absolute:
            link_buffer(parent, name)  # Same strict one-component grammar; no path authority.
        elif parent is not None or create or not re.fullmatch(r"[A-Za-z]:\\[A-Za-z0-9_ .\\-]+", name, re.ASCII):
            raise Refused("unsafe_root")
        if share not in (1, 7):
            raise Refused("unsafe_root")
        c, t = self.c, self.types
        value = ("\\??\\" + name) if absolute else name
        wide = c.create_unicode_buffer(value)
        encoded = value.encode("utf-16-le")
        if len(encoded) > 1024:
            raise Refused("unsafe_root")
        us = t.us(len(encoded), len(encoded) + 2, c.addressof(wide))
        attributes = t.oa(c.sizeof(t.oa), parent, c.addressof(us), 0x40, self.descriptor if create else None, None)
        io, handle = t.iosb(), self.ptr()
        io.result.status, io.information = 0x7F7F7F7F, 2**64 - 1
        if create:
            if type(directory) is not bool:
                raise Refused("unsafe_root")
            disposition, options = create_options("create_directory")[:2] if directory else (2, 0x60)
            desired = 0x1300A7 if directory else 0x130083
        else:
            disposition, options, _ = create_options("inspect")
            desired = 0x120080
        if access is not None:
            if create or access not in (0x120080, 0x130080, 0x130081, 0x1300A7):
                raise Refused("unsafe_root")
            desired = access

        def operation():
            status = (
                self.NtCreateFile(
                    c.byref(handle),
                    desired,
                    c.byref(attributes),
                    c.byref(io),
                    None,
                    0x10 if create and directory else 0x80,
                    share,
                    disposition,
                    options,
                    None,
                    0,
                )
                & 0xFFFFFFFF
            )
            ok = creation_completed(status, io.result.status, io.information, create=create)
            self.event("NtCreateFile", status, ok)
            if status == 0x103 or io.result.status == 0x103 or (0 < status < 0x80000000):
                self.pending([wide, us, attributes, io, handle], handle.value)
            if not ok:
                if status == 0 or handle.value is not None:
                    # A success-shaped but unproved handle is retained, never narrowed/adopted.
                    self.pending([wide, us, attributes, io, handle], handle.value)
                return status, None
            self.owned.add(handle.value)
            if create:
                self.unsafe_new = True
            return status, handle.value

        status, actual = private_create(self.policy, operation) if create else operation()
        if actual is None:
            return status, None
        try:
            observed = self.inspect(actual, directory=directory, allow_tag=not create)
            if create:
                validate_private_policy(self.security(actual))
            record = observed | {"handle": actual, "parent": parent, "name": name, "deleted": False}
            if create:
                self.entries.append(record)
                self.unsafe_new = False
            return status, record
        except Exception:
            self.close(actual)
            raise

    def create(self, parent, name, *, directory, share=7):
        handle = self.directory_handle(parent)
        status, record = self.native_open(handle, name, create=True, directory=directory, share=share)
        if status != 0 or record is None:
            raise Refused("api_failure")
        return record

    def directory_handle(self, record):
        if type(record) is not dict or record.get("handle") not in self.owned.handles:
            raise Refused("unsafe_root")
        observed = self.inspect(record["handle"], allow_tag=True)
        try:
            return admit_directory(observed, record["identity"], lambda: record["handle"])
        except ValueError as error:
            raise Refused("unsafe_root") from error

    def observe(self, parent, name, expected=None, *, directory=None, access=None):
        status, record = self.native_open(parent, name, directory=directory, access=access)
        if status != 0 or record is None:
            raise Refused("api_failure")
        try:
            if expected is not None and record["identity"] != expected:
                raise Refused("unsafe_root")
            return record
        finally:
            self.close(record["handle"])

    def io(self, handle, data=None):
        """Only tiny64-byte fixture IO; reports use the separately capped writer."""
        c, done = self.c, self.u32()
        self.boolean(self.SetFilePointerEx(handle, 0, None, 0), "SetFilePointerEx")
        if data is not None:
            if type(data) is not bytes or len(data) != 64:
                raise Refused("privacy_refused")
            buffer = c.create_string_buffer(data, 64)
            self.transfer(handle, buffer, 64, done, write=True)
            if done.value != 64:
                raise Refused("api_failure")
            return None
        buffer = c.create_string_buffer(65)
        self.transfer(handle, buffer, 65, done, write=False)
        if done.value != 64:
            raise Refused("api_failure")
        return buffer.raw[:64]

    def transfer(self, handle, buffer, size, done, *, write):
        """Retain all buffers on any unexpected pending synchronous Win32 IO."""
        if handle not in self.owned.handles or type(write) is not bool:
            raise Refused("unsafe_root")
        operation, name = (self.WriteFile, "WriteFile") if write else (self.ReadFile, "ReadFile")
        result = operation(handle, buffer, size, self.c.byref(done), None)
        if not result and self.c.get_last_error() in (996, 997):
            self.pending([buffer, done], handle)
        self.boolean(result, name)

    def set_information(self, handle, value, information):
        """Only basic11/FALSE and exact-owned basic13 disposition are callable."""
        if handle not in self.owned.handles or information not in (11, 13) or not self.nt_ready:
            raise Refused("unsafe_root")
        if information == 13 and value != b"\x01":
            raise Refused("unsafe_root")
        c, io = self.c, self.types.iosb()
        io.result.status, io.information = 0x7F7F7F7F, 2**64 - 1
        buffer = c.create_string_buffer(value, len(value))
        status = self.NtSetInformationFile(handle, c.byref(io), buffer, len(value), information) & 0xFFFFFFFF
        ok = completed(status, io.result.status)
        self.event("NtSetInformationFile", status, ok)
        if status == 0x103 or io.result.status == 0x103 or (0 < status < 0x80000000) or status == 0 and not ok:
            self.pending([buffer, io], handle)
        return status

    def link(self, source, destination, name):
        if (
            source["directory"]
            or source["tag"]
            or destination["handle"] not in self.owned.handles
            or not destination["directory"]
            or self.inspect(source["handle"], directory=False)["identity"] != source["identity"]
            or self.inspect(destination["handle"], directory=True)["identity"] != destination["identity"]
        ):
            raise Refused("unsafe_root")
        return self.set_information(source["handle"], link_buffer(destination["handle"], name), 11)

    def remove(self, record):
        """Disposition only an exact registered object; prove named absence after close."""
        if record not in self.entries or record["deleted"] or record["handle"] not in self.owned.handles:
            raise Refused("cleanup_failed")
        actual = self.inspect(record["handle"], directory=record["directory"])
        if actual["identity"] != record["identity"]:
            raise Refused("cleanup_failed")
        self.observe(record["parent"], record["name"], record["identity"], directory=record["directory"])
        if self.set_information(record["handle"], b"\x01", 13) != 0:
            raise Refused("cleanup_failed")
        self.close(record["handle"])
        record["deleted"] = True
        status, residue = self.native_open(record["parent"], record["name"])
        if residue is not None:
            self.close(residue["handle"])
        if status != 0xC0000034 or residue is not None:
            raise Refused("cleanup_failed")

    def dll_hashes(self):
        """Bind the actual loaded system32 modules, not guessed SDK/package binaries."""
        result = {}
        libraries = [("kernel32", self.kernel), ("advapi32", self.advapi)]
        if self.nt_ready:
            libraries.append(("ntdll", self.nt))
        for label, library in libraries:
            path = self.c.create_unicode_buffer(1024)
            count = self.GetModuleFileNameW(library._handle, path, 1024)
            expected = ntpath.join(os.environ["SystemRoot"], "System32", label + ".dll")
            if not 0 < count < 1024 or ntpath.normcase(path.value) != ntpath.normcase(expected):
                raise Refused("source_mismatch")
            result[label] = file_digest(path.value)
        return result

    def close_remaining(self):
        """Attempt each registered completed handle once; no uncertain close/retry."""
        if self.inflight or self.owned.inflight:
            return False
        failed = False
        for handle in list(self.owned.handles):
            if handle in self.owned.uncertain:
                failed = True
                continue
            try:
                self.close(handle)
            except Refused:
                failed = True
        if self.descriptor is not None and not self.owned.uncertain:
            pointer, self.descriptor = self.descriptor, None
            try:
                self.free(pointer)
            except Refused:
                failed = True
        return not (failed or self.owned.handles or self.owned.unconfirmed)


def file_digest(path):
    """Bind an actually read public source/tool/header file, without logging it."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(65536):
            digest.update(block)
    return digest.hexdigest()


def fixed_manifest():
    """The complete non-executable inventory shared by both original axes."""
    return {
        "schema": "task155-manifest-v1",
        "cases": list(CASE_IDS),
        "limits": case_limits(),
        "ordinaryOnly": sorted(ORDINARY_ONLY),
        "ramOnly": sorted(RAM_ONLY),
        "driverSeconds": 840,
        "setupSeconds": 180,
        "barrierSeconds": 10,
        "axes": ["3.12", "3.13"],
        "applicationHead": SOURCE_SHA,
        "packages": [list(value) for value in PACKAGES],
        "packageVersion": PACKAGE_VERSION,
        "linkClass": 11,
        "linkReplace": False,
        "expectedLinkNameOffset": 20,
    }


def bounded_tool(arguments, environment, cwd, deadline, *, cap=65536):
    """Host-only owned tool process, bounded RAM pipes and no shell/log fallback."""
    import subprocess
    import threading
    import time

    if not admitted(os.environ, sys.platform, sys.version_info[:2], struct.calcsize("P") * 8):
        raise Refused("platform_ineligible")
    if not arguments or not os.path.isabs(arguments[0]) or time.monotonic() >= deadline:
        raise Refused("timeout")
    process = subprocess.Popen(
        arguments,
        cwd=cwd,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    output, overflow, lock = bytearray(), threading.Event(), threading.Lock()

    def drain(stream):
        try:
            while block := stream.read(4096):
                with lock:
                    remaining = cap - len(output)
                    output.extend(block[:remaining])
                    if len(block) > remaining:
                        overflow.set()
                if overflow.is_set():
                    return
        finally:
            stream.close()

    readers = [
        threading.Thread(target=drain, args=(stream,), daemon=True) for stream in (process.stdout, process.stderr)
    ]
    for reader in readers:
        reader.start()
    refused = False
    try:
        while process.poll() is None:
            if overflow.is_set() or time.monotonic() >= deadline:
                refused = True
                process.terminate()  # This registered child only, never a process group/global drain.
                break
            time.sleep(0.01)
        try:
            result = process.wait(timeout=min(2, max(0.01, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            process.kill()  # Same owned child; no retry of its command.
            process.wait(timeout=2)
            refused = True
        for reader in readers:
            reader.join(timeout=2)
        if refused or overflow.is_set() or any(reader.is_alive() for reader in readers):
            raise Refused("timeout" if not overflow.is_set() else "privacy_refused")
        return result, bytes(output)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2)


def source_guard(application, observer, environment, deadline):
    """Read-only exact checkouts/blobs; never import the frozen application."""
    import shutil

    git = shutil.which("git.exe")
    if git is None:
        raise Refused("source_mismatch")
    child = {
        key: value
        for key, value in environment.items()
        if key.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC"}
    }
    child.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_OPTIONAL_LOCKS="0",
        GIT_TERMINAL_PROMPT="0",
        GIT_CONFIG_COUNT="0",
    )
    hashes = {}
    for root, expected in ((application, SOURCE_SHA), (observer, environment["GITHUB_SHA"])):
        code, head = bounded_tool([git, "rev-parse", "HEAD"], child, root, deadline)
        if code != 0 or head.strip() != expected.encode("ascii"):
            raise Refused("source_mismatch")
        code, _ = bounded_tool([git, "diff", "--no-ext-diff", "--quiet", "HEAD", "--"], child, root, deadline)
        if code != 0:
            raise Refused("source_mismatch")
    for label, relative in SOURCE_PATHS.items():
        code, blob = bounded_tool(
            [git, "show", f'{environment["GITHUB_SHA"]}:{relative}'], child, observer, deadline, cap=262144
        )
        actual = observer.joinpath(*relative.split("/")).read_bytes()
        if code != 0 or actual != blob or len(actual) > 262144:
            raise Refused("source_mismatch")
        hashes[label] = hashlib.sha256(actual).hexdigest()
    hashes["git"] = file_digest(git)
    hashes["manifest"] = hashlib.sha256(
        json.dumps(fixed_manifest(), sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    return hashes


def prepare_sdk(observer, runner_temp, environment, metadata, deadline, emit):
    """Observe pinned public bytes/headers; missing signature proof holds P03/NT."""
    if not admitted(environment, sys.platform, sys.version_info[:2], struct.calcsize("P") * 8):
        raise Refused("platform_ineligible")
    import ssl
    import tempfile
    import time
    import urllib.request
    import zipfile

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *_args, **_kwargs):
            raise Refused("dependency_failed")

    # No NuGet/.NET process, extensions, provider discovery, restore or user cache.
    tooling = Path(tempfile.mkdtemp(prefix="task155-public-", dir=runner_temp))
    inputs = dependency_inputs(str(tooling), environment)
    (tooling / "scratch").mkdir()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ssl.create_default_context()), NoRedirect()
    )
    index_url = "https://api.nuget.org/v3/index.json"
    with opener.open(
        urllib.request.Request(index_url, headers={"User-Agent": "Task155-diagnostic/1"}, method="GET"),
        timeout=min(20, max(0.01, deadline - time.monotonic())),
    ) as response:
        if response.status != 200 or response.geturl() != index_url:
            raise Refused("dependency_failed")
        index_body = response.read(65537)
        if len(index_body) > 65536:
            raise Refused("dependency_failed")
        feed_base(json.loads(index_body))
    emit("https", 200, True, count=3)
    header_files, expanded = {}, 0
    for index, (package, label) in enumerate(zip(inputs["packages"], ("wdk", "sdk-x64", "sdk"))):
        if time.monotonic() >= deadline:
            raise Refused("timeout")
        archive = tooling / f'{package["id"]}.{PACKAGE_VERSION}.nupkg'
        request = urllib.request.Request(package["url"], headers={"User-Agent": "Task155-diagnostic/1"}, method="GET")
        with (
            opener.open(request, timeout=min(20, max(0.01, deadline - time.monotonic()))) as response,
            archive.open("xb") as output,
        ):
            download_response(
                response.status,
                response.geturl(),
                response.headers.get("Content-Length"),
                response.headers.get("Content-Encoding"),
                package,
            )

            class PublicTee:
                def read(self, length):
                    if time.monotonic() >= deadline:
                        raise Refused("timeout")
                    block = response.read(length)
                    if output.write(block) != len(block):
                        raise Refused("dependency_failed")
                    return block

            try:
                verify_archive(PublicTee(), package["size"], package["sha512"])
            except ValueError as error:
                raise Refused("dependency_failed") from error
        emit("https", 200, True, count=index)
        metadata["packages"][label] = {
            "verified": False,
            "canonicalBytes": True,
            "headersVerified": False,
            "signatureVerification": "UNEXECUTED",
            "size": package["size"],
        }
        seen = set()
        with zipfile.ZipFile(archive) as retained:
            entries = retained.infolist()
            if len(entries) > 65536:
                raise Refused("dependency_failed")
            for member in entries:
                if time.monotonic() >= deadline:
                    raise Refused("timeout")
                if member.is_dir():
                    continue
                if member.filename.casefold() in seen:
                    raise Refused("dependency_failed")
                seen.add(member.filename.casefold())
                parts = header_member(member.filename, member.file_size, member.external_attr)
                if parts is None:
                    continue  # No package executables, libraries, props, scripts or drivers extracted.
                expanded += member.file_size
                if expanded > 1024**3:
                    raise Refused("dependency_failed")
                target = tooling.joinpath("headers", label, *parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with retained.open(member) as source:
                    content = source.read(16 * 1024**2 + 1)
                if len(content) != member.file_size:
                    raise Refused("dependency_failed")
                with target.open("xb") as output:
                    if output.write(content) != len(content):
                        raise Refused("dependency_failed")
                expected = hashlib.sha256(content).hexdigest()
                if file_digest(target) != expected:
                    raise Refused("dependency_failed")
                header_files[target] = expected
        metadata["packages"][label]["headersVerified"] = True
        emit("archive", None, True, flag=True, count=index)
    roots = []
    for name in ("Windows.h", "winternl.h", "ntifs.h", "wdm.h", "ntdef.h", "stdio.h"):
        matches = [path for path in header_files if path.name.lower() == name.lower()]
        if len(matches) != 1 or "10.0.28000.0" not in matches[0].parts:
            raise Refused("missing_sdk")
        if matches[0].parent not in roots:
            roots.append(matches[0].parent)
    # This package-header observation is not the later full compiler include closure.
    digest = hashlib.sha256(b"task155-package-headers-v1\0")
    for path, identity in sorted(header_files.items()):
        digest.update(str(path.relative_to(tooling)).encode("ascii") + b"\0" + bytes.fromhex(identity))
    metadata["hashes"]["headers"] = digest.hexdigest()

    def compile_sdk():
        compiler_root = Path(environment.get("PROGRAMFILES", "")) / "Microsoft Visual Studio"
        compilers = sorted(compiler_root.glob("*/Enterprise/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"))
        if len(compilers) != 1:
            raise Refused("missing_sdk")
        compiler = compilers[0]
        vc_include = compiler.parents[3] / "include"
        if not vc_include.is_dir():
            raise Refused("missing_sdk")
        for path in sorted(vc_include.rglob("*")):
            if time.monotonic() >= deadline:
                raise Refused("timeout")
            if path.is_file():
                if path.is_symlink() or path.stat().st_file_attributes & 0x400 or path.stat().st_size > 16 * 1024**2:
                    raise Refused("missing_sdk")
                digest.update(
                    str(path.relative_to(vc_include)).encode("utf-8") + b"\0" + bytes.fromhex(file_digest(path))
                )
        metadata["hashes"].update(compiler=file_digest(compiler), headers=digest.hexdigest())
        abi = abi_inputs(
            str(compiler),
            str(observer / SOURCE_PATHS["abi"]),
            tuple(str(path) for path in (vc_include, *roots)),
            str(tooling),
        )
        for name, text in abi["wrappers"].items():
            (tooling / name).write_text(text, encoding="ascii")
        child = inputs["environment"]
        child["PATH"] = str(compiler.parent) + os.pathsep + child.get("PATH", "")
        before = {str(path.relative_to(tooling)) for path in tooling.rglob("*") if path.is_file()}
        for index, command in enumerate(abi["commands"]):
            metadata["abi"]["calls"] += 1
            code, captured = bounded_tool(command, child, tooling, deadline)
            emit("compiler", code & 0xFFFFFFFF, code == 0, flag=index == 1, count=index)
            metadata["abi"]["positive" if index == 0 else "negative"] = code
            if index == 1:
                metadata["abi"]["marker"] = b"TASK155_LINK_NAME_OFFSET" in captured
        after = {str(path.relative_to(tooling)) for path in tooling.rglob("*") if path.is_file()}
        proof = metadata["abi"]
        if (
            after != before
            or proof["positive"] != 0
            or proof["negative"] in (None, 0)
            or not proof["marker"]
            or proof["calls"] != 2
        ):
            raise Refused("abi_failed")
        return dict(proof)

    return admit_compilation(metadata["packages"], compile_sdk)


def exercise_case(api, case, root, token):
    """One fixed native observation; each case's fixtures are retired by its caller."""
    import threading

    data = b"A" * 64
    if case == "A01":
        api.phase = "call"
        record = api.create(root, "private-dir", directory=True)
        api.phase = "verify"
        validate_private_policy(api.security(record["handle"]))
        api.inspect(record["handle"], directory=True)
    elif case == "A02":
        api.phase = "call"
        record = api.create(root, "private-file", directory=False)
        api.io(record["handle"], data)
        api.phase = "verify"
        if api.io(record["handle"]) != data:
            raise Refused("api_failure")
    elif case in ("D01", "D02", "D05", "D06"):
        if case in ("D01", "D02", "D06"):
            record = api.create(root, "subject", directory=case != "D02")
            if case == "D02":
                api.io(record["handle"], data)
        api.phase = "call"
        if case == "D01":
            status, observed = api.native_open(root["handle"], "subject")
            if status != 0 or observed is None:
                raise Refused("api_failure")
            try:
                api.directory_handle(observed)
                if observed["identity"] != record["identity"]:
                    raise Refused("unsafe_root")
            finally:
                api.close(observed["handle"])
        elif case == "D02":
            # The actual create consumer must refuse the wrong parent before NtCreateFile.
            try:
                api.create(record, "forbidden", directory=True)
            except Refused as error:
                if error.reason != "unsafe_root":
                    raise
            else:
                raise Refused("unsafe_root")
            if api.io(record["handle"]) != data:
                raise Refused("unsafe_root")
        elif case == "D05":
            record = api.create(root, "subject", directory=True)
        else:
            status, unexpected = api.native_open(root["handle"], "subject", create=True, directory=True)
            if status != 0xC0000035 or unexpected is not None:
                raise Refused("unsafe_root")
        api.phase = "verify"
        api.observe(root["handle"], "subject", record["identity"], directory=case != "D02")
    elif case in ("L01", "L02", "L03", "L04"):
        stage = api.create(root, "staging", directory=True)
        destination = api.create(root, "destination", directory=True)
        source = api.create(stage, "source-a", directory=False)
        api.io(source["handle"], data)
        occupied = None
        if case in ("L02", "L03"):
            occupied = api.create(destination, "final", directory=False)
            api.io(occupied["handle"], data if case == "L02" else b"B" * 64)
            if occupied["identity"] == source["identity"]:
                raise Refused("unsafe_root")
        second = None
        if case == "L04":
            second = api.create(stage, "source-b", directory=False)
            api.io(second["handle"], b"B" * 64)
        api.phase = "call"
        if case != "L04":
            status = api.link(source, destination, "final")
            expected = 0xC0000035 if occupied is not None else 0
            if status != expected:
                raise Refused("api_failure")
            winner = source
        else:
            barrier, results, failures = threading.Barrier(2, timeout=10), [None, None], []
            expected_sid = api.token_sid

            def publish(index, entry):
                try:
                    if api.token() != token or api.token_sid != expected_sid:
                        raise Refused("privacy_refused")
                    barrier.wait(timeout=10)
                    results[index] = api.link(entry, destination, "final")
                except Exception:  # noqa: BLE001 -- Only a closed actor fault may cross the private protocol.
                    failures.append(True)  # Never serialize an actor exception or traceback.
                    barrier.abort()

            actors = [
                threading.Thread(target=publish, args=(index, entry), daemon=True)
                for index, entry in enumerate((source, second))
            ]
            for actor in actors:
                actor.start()
            for actor in actors:
                actor.join(timeout=10)
            if api.inflight or any(actor.is_alive() for actor in actors):
                raise Uncertain()
            if failures or sorted(results, key=lambda value: -1 if value is None else value) != [0, 0xC0000035]:
                raise Refused("api_failure")
            winner = (source, second)[results.index(0)]
        api.phase = "verify"
        if api.io(source["handle"]) != data or second is not None and api.io(second["handle"]) != b"B" * 64:
            raise Refused("unsafe_root")
        if occupied is not None:
            api.observe(destination["handle"], "final", occupied["identity"], directory=False)
            if api.io(occupied["handle"]) != (data if case == "L02" else b"B" * 64):
                raise Refused("unsafe_root")
        else:
            status, final = api.native_open(destination["handle"], "final", directory=False, access=0x130081)
            if status != 0 or final is None or final["identity"] != winner["identity"]:
                raise Refused("unsafe_root")
            validate_private_policy(api.security(final["handle"]))
            api.entries.append(final)  # Exact new hardlink entry, separately owned from its source.
            if api.io(final["handle"]) != (data if winner is source else b"B" * 64):
                raise Refused("unsafe_root")
    elif case == "R01":
        if not token_eligibility(token)[1]:
            raise Refused("privacy_refused")
        parent = api.create(root, "race-parent", directory=True, share=1)
        barrier, results, failures = threading.Barrier(2, timeout=10), {}, []
        expected_sid = api.token_sid
        source_path, target_path = ntpath.join(api.fixture_path, "race-parent"), ntpath.join(
            api.fixture_path, "renamed-parent"
        )

        def actor(kind):
            try:
                if api.token() != token or api.token_sid != expected_sid:
                    raise Refused("privacy_refused")
                barrier.wait(timeout=10)
                if kind == "rename":
                    ok = bool(api.MoveFileExW(source_path, target_path, 0))
                    status = 0 if ok else api.c.get_last_error() & 0xFFFFFFFF
                    api.event("MoveFileExW", status, ok)
                    results[kind] = (ok, status)
                else:
                    results[kind] = api.create(parent, "child", directory=True)
            except Exception:  # noqa: BLE001 -- Suppress raw actor traceback; the case records a closed failure.
                failures.append(True)
                barrier.abort()

        api.phase = "call"
        actors = [threading.Thread(target=actor, args=(kind,), daemon=True) for kind in ("rename", "create")]
        for thread in actors:
            thread.start()
        for thread in actors:
            thread.join(timeout=10)
        if api.inflight or any(thread.is_alive() for thread in actors):
            raise Uncertain()
        if failures or set(results) != {"rename", "create"} or results["rename"][0] or results["rename"][1] == 0:
            raise Refused("unsafe_root")
        api.phase = "verify"
        api.observe(root["handle"], "race-parent", parent["identity"], directory=True)
        api.observe(parent["handle"], "child", results["create"]["identity"], directory=True)
    else:
        raise Refused("internal_error")
    api.event("check", None, True, flag=True)


def native_worker(connection, stop, settings):
    """One registered same-token case process; parent enforces every smaller cap."""
    import threading
    import time

    api, sent, send_lock = None, 0, threading.Lock()
    metadata, environment = settings["metadata"], dict(os.environ)

    def send(kind, value):
        with send_lock:
            connection.send((kind, value))

    def emit(value):
        nonlocal sent
        with send_lock:
            if sent >= 1024:
                raise Refused("privacy_refused")
            sent += 1
            connection.send(("event", value))

    def begin(case):
        if stop.is_set():
            raise Refused("timeout")
        send("begin", case)
        if api is not None:
            api.case, api.phase = case, "setup"

    def row(case, outcome, reason, profile="none", phases=None):
        send("row", case_row(case, outcome, reason, profile, phases))

    try:
        # Same four actual source bytes, independently checked in each owned worker.
        for label, relative in settings["paths"].items():
            if file_digest(Path(settings["observer"]) / relative) != metadata["hashes"][label]:
                raise Refused("source_mismatch")
        begin("P02")
        api = WindowsApi(emit)
        token = api.token()
        metadata["token"], metadata["build"] = token, sys.getwindowsversion().build
        metadata["hashes"].update(api.dll_hashes())
        diagnostic, ordinary, _ = token_eligibility(token)
        profile = "ordinary" if ordinary else "elevatedDiagnostic" if diagnostic else "none"
        send("metadata", metadata)
        row("P02", "PASS" if diagnostic else "UNEXECUTED", "ok" if diagnostic else "privacy_refused", profile)
        if not diagnostic:
            raise Refused("privacy_refused")
        begin("P03")
        proof = prepare_sdk(
            Path(settings["observer"]), settings["runnerTemp"], environment, metadata, time.monotonic() + 180, api.event
        )
        api.enable_nt(proof)
        metadata["hashes"].update(api.dll_hashes())
        send("metadata", metadata)
        row("P03", "PASS", "ok", profile)
        begin("P04")
        api.phase = "call"
        root, report = api.bootstrap(settings["runnerTemp"], "task155-fixtures", "task155-report", token)
        metadata["filesystem"] = "NTFS"
        api.fixture_path = ntpath.join(settings["runnerTemp"], "task155-fixtures")
        outside = api.create(root, "outside", directory=True)
        sentinel = api.create(outside, "sentinel", directory=False)
        api.io(sentinel["handle"], b"S" * 64)
        # P04 transfers its explicit shared fixture/output leases to T01/publication.
        api.phase = "teardown"
        api.event("check", None, True, count=4)
        send("metadata", metadata)
        row("P04", "PASS", "ok", profile)
        halted = False
        for case in CASE_IDS[4:-1]:
            if case in RAM_ONLY:
                continue  # Parent executes these five real pure consumers exactly once.
            begin(case)
            if case in ORDINARY_ONLY and not ordinary:
                row(case, "UNEXECUTED", "ordinary_token_required")
                continue
            if case in ("D03", "D04", "D07", "D08", "R02", "R03"):
                # No ordinary tag constructor satisfies both the reviewed privilege and
                # explicit creation-time P1 descriptor contracts in this first source.
                row(case, "UNEXECUTED", "unsupported_tag")
                continue
            if halted:
                row(case, "UNEXECUTED", "unsafe_root")
                continue
            offset = len(api.entries)
            phases = dict.fromkeys(PHASES, "PASS")
            reason, outcome = "ok", "PASS"
            try:
                if api.token() != token:
                    raise Refused("privacy_refused")
                exercise_case(api, case, root, token)
            except Uncertain:
                raise
            except Exception as error:  # noqa: BLE001 -- Preserve the closed refusal and halt further experiments.
                outcome, reason = "FAIL", error.reason if isinstance(error, Refused) else "internal_error"
                current = PHASES.index(api.phase)
                phases = {
                    phase: "PASS" if index < current else "FAIL" if index == current else "UNEXECUTED"
                    for index, phase in enumerate(PHASES)
                }
                halted = True
            finally:
                api.phase = "teardown"
            try:
                for record in api.entries[offset:][::-1]:
                    if not record["deleted"]:
                        api.remove(record)
                if (
                    api.inspect(sentinel["handle"], directory=False)["identity"] != sentinel["identity"]
                    or api.io(sentinel["handle"]) != b"S" * 64
                ):
                    raise Refused("unsafe_root")
                phases["teardown"] = "PASS"
            except Uncertain:
                raise
            except Exception:  # noqa: BLE001 -- Any teardown fault revokes completion without raw exception text.
                outcome, reason, phases["teardown"], halted = "FAIL", "cleanup_failed", "FAIL", True
            row(case, outcome, reason, profile, phases)
        begin("T01")
        api.phase = "verify"
        if (
            api.io(sentinel["handle"]) != b"S" * 64
            or api.inspect(sentinel["handle"], directory=False)["identity"] != sentinel["identity"]
        ):
            raise Refused("cleanup_failed")
        api.phase = "teardown"
        for record in api.entries[::-1]:
            if not record["deleted"] and not record.get("retained"):
                api.remove(record)
        report_identity = report["identity"]
        if api.unsafe_new or not api.close_remaining():
            raise Refused("cleanup_failed")
        send("ready", {"metadata": metadata, "proof": proof, "reportIdentity": report_identity})
        if not stop.wait(timeout=2):
            raise Refused("timeout")
        # Parent credits T01 only after independently observing this process's exit0.
    except Uncertain:
        send("uncertain", True)
        # Retain api.keepalive, descriptors and handles. Only parent retires this child.
        while True:
            threading.Event().wait(0.5)
    except BaseException as error:  # noqa: BLE001 -- Worker boundary never emits raw exceptions or frees in-flight IO.
        if api is not None and api.inflight:
            send("uncertain", True)
            while True:
                threading.Event().wait(0.5)
        reason = error.reason if isinstance(error, Refused) else "internal_error"
        metadata["filesystem"] = getattr(api, "filesystem", metadata["filesystem"])
        residue = api is not None and (
            getattr(api, "unsafe_new", False)
            or any(not entry["deleted"] and not entry.get("retained") for entry in getattr(api, "entries", ()))
        )
        cleanup = (api.close_remaining() if api is not None else True) and not residue
        send("fault", {"reason": reason, "cleanup": cleanup, "metadata": metadata})
        stop.wait(timeout=2)
    finally:
        connection.close()


def report_worker(connection, settings):
    """Separately bounded retained-output writer; explicit P1 before every byte."""
    api = None
    try:
        metadata, payload = settings["metadata"], settings["payload"].encode("ascii")
        for label, relative in settings["paths"].items():
            if file_digest(Path(settings["observer"]) / relative) != metadata["hashes"][label]:
                raise Refused("source_mismatch")
        if len(payload) > 262144:
            raise Refused("privacy_refused")
        # Validate bytes independently at the last writer boundary, not just in parent.
        value = json.loads(payload)
        if (
            encode_result(
                {key: item for key, item in value.items() if key not in ("metadata", "events")},
                value["metadata"],
                value["events"],
            )
            != payload
        ):
            raise Refused("privacy_refused")
        api = WindowsApi(lambda _: None)  # Writer outcomes are a separate closed postlude.
        api.case, api.phase = "T01", "teardown"
        if api.token() != metadata["token"] or not token_eligibility(metadata["token"])[2]:
            raise Refused("privacy_refused")
        api.enable_nt(settings["proof"])
        api.make_descriptor()
        authority = api.win_open_directory(settings["runnerTemp"])
        api.inspect(authority, directory=True)
        validate_authority(api.security(authority, authority=True))
        path = ntpath.join(settings["runnerTemp"], "task155-report")
        status, root = api.native_open(None, path, absolute=True, directory=True, access=0x1300A7)
        expected = bytes.fromhex(settings["reportIdentity"])
        if status != 0 or root is None or len(expected) != 24 or root["identity"] != expected:
            raise Refused("privacy_refused")
        validate_private_policy(api.security(root["handle"]))
        record = api.create(root, "capsule", directory=False)
        # create() has already proved explicit new-file owner/P1 by held handle.
        c, offset = api.c, 0
        while offset < len(payload):
            block = payload[offset : offset + 65536]
            buffer, done = c.create_string_buffer(block, len(block)), api.u32()
            api.transfer(record["handle"], buffer, len(block), done, write=True)
            if not 1 <= done.value <= len(block):
                raise Refused("api_failure")
            offset += done.value
        api.boolean(api.SetFilePointerEx(record["handle"], 0, None, 0), "SetFilePointerEx")
        readback = bytearray()
        while len(readback) <= len(payload):
            buffer, done = c.create_string_buffer(65536), api.u32()
            api.transfer(record["handle"], buffer, min(65536, len(payload) + 1 - len(readback)), done, write=False)
            if done.value == 0:
                break
            readback.extend(buffer.raw[: done.value])
        if bytes(readback) != payload or not api.close_remaining():
            raise Refused("cleanup_failed")
        connection.send(("written", {"closed": True, "digest": hashlib.sha256(payload).hexdigest()}))
    except BaseException:  # noqa: BLE001 -- Private output failures have only a closed failure postlude.
        if api is not None and api.inflight:
            import threading

            connection.send(("uncertain", True))
            while True:
                threading.Event().wait(0.5)
        if api is not None:
            api.close_remaining()
        connection.send(("written", {"closed": False, "digest": None}))
    finally:
        connection.close()


def child_entry(mode):
    """Only fixed diagnostic/writer modes over private bounded RAM pipes."""
    import threading

    class Wire:
        def __init__(self, stream):
            self.stream = stream

        def send(self, value):
            kind, item = value
            if kind == "ready":
                item = dict(item)
                item["reportIdentity"] = item["reportIdentity"].hex()
            encoded = json.dumps((kind, item), separators=(",", ":"), ensure_ascii=True).encode("ascii")
            if len(encoded) > 16384:
                raise Refused("privacy_refused")
            self.stream.write(encoded + b"\n")
            self.stream.flush()

        def close(self):
            self.stream.close()

    if mode not in ("--native-child", "--report-child") or not admitted(
        os.environ, sys.platform, sys.version_info[:2], struct.calcsize("P") * 8
    ):
        return 2
    try:
        raw = sys.stdin.buffer.readline(524289)
        if len(raw) > 524288 or not raw.endswith(b"\n"):
            return 2
        settings = json.loads(raw)
        if type(settings) is not dict or settings.get("paths") != SOURCE_PATHS:
            return 2
        wire = Wire(sys.stdout.buffer)
        if mode == "--report-child":
            report_worker(wire, settings)
        else:
            stop = threading.Event()

            def commands():
                if sys.stdin.buffer.readline(6) == b"STOP\n":
                    stop.set()

            command_reader = threading.Thread(target=commands, daemon=True)
            command_reader.start()
            native_worker(wire, stop, settings)
            command_reader.join(timeout=1)
            if command_reader.is_alive():
                return 2
        return 0
    except BaseException:  # noqa: BLE001 -- Child protocol boundary returns a code and no raw traceback.
        # Parent captures even interpreter/pipe failure stderr privately; no raw fallback.
        return 2


def supervise_worker(mode, settings, environment, deadline, consume):
    """Bound one registered child and its private pipes; never a global signal/drain."""
    import queue
    import subprocess
    import threading
    import time

    if mode not in ("--native-child", "--report-child") or not admitted(
        environment, sys.platform, sys.version_info[:2], struct.calcsize("P") * 8
    ):
        raise Refused("platform_ineligible")
    child_environment = {
        key: value
        for key, value in environment.items()
        if key.upper()
        in {
            "SYSTEMROOT",
            "WINDIR",
            "PATH",
            "PATHEXT",
            "COMSPEC",
            "PROGRAMFILES",
            "RUNNER_TEMP",
            "GITHUB_ACTIONS",
            "RUNNER_OS",
            "RUNNER_ARCH",
            "GITHUB_EVENT_NAME",
            "GITHUB_REF",
            "GITHUB_RUN_ATTEMPT",
            "GITHUB_RUN_ID",
            "GITHUB_JOB",
            "GITHUB_REPOSITORY",
            "GITHUB_SHA",
        }
    }
    child = subprocess.Popen(
        [sys.executable, "-I", str(Path(__file__).absolute()), mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=child_environment,
        cwd=settings["observer"],
        shell=False,
    )
    messages, broken, stop_readers = queue.Queue(maxsize=64), threading.Event(), threading.Event()
    count = [0]

    def protocol():
        try:
            while raw := child.stdout.readline(16385):
                count[0] += len(raw)
                if len(raw) > 16384 or count[0] > 262144 or not raw.endswith(b"\n"):
                    broken.set()
                    return
                try:
                    message = json.loads(raw)
                    if type(message) is not list or len(message) != 2 or type(message[0]) is not str:
                        raise ValueError("Invalid private protocol")
                except (ValueError, UnicodeError):
                    broken.set()
                    return
                while not stop_readers.is_set():
                    try:
                        messages.put(message, timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if stop_readers.is_set():
                    return
        finally:
            child.stdout.close()

    def stderr():
        size = 0
        try:
            while block := child.stderr.read(4096):
                size += len(block)
                if size > 65536:
                    broken.set()
                    return
                # Discard private raw stderr; it is never a receipt, artifact or log.
        finally:
            child.stderr.close()

    readers = [threading.Thread(target=function, daemon=True) for function in (protocol, stderr)]
    for reader in readers:
        reader.start()
    current, case_deadline = (
        "P02" if mode == "--native-child" else "T01",
        min(deadline, time.monotonic() + (20 if mode == "--native-child" else 100)),
    )
    stopped, reason, progress, terminal = False, None, CaseProgress(), False
    try:
        data = json.dumps(settings, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        if len(data) > 524287:
            raise Refused("privacy_refused")
        child.stdin.write(data + b"\n")
        child.stdin.flush()
        while child.poll() is None or not messages.empty() or readers[0].is_alive():
            now = time.monotonic()
            if broken.is_set() or now >= min(deadline, case_deadline):
                reason = "privacy_refused" if broken.is_set() else "timeout"
                break
            try:
                kind, value = messages.get(timeout=0.05)
            except queue.Empty:
                continue
            if kind == "uncertain":
                reason = "unknown_completion"
                break
            try:
                if mode == "--report-child":
                    if kind != "written" or terminal:
                        raise ValueError("Unexpected output writer message")
                    terminal = True
                elif kind == "begin":
                    progress.begin(value)
                    if value != current:
                        current, case_deadline = value, min(deadline, now + case_limits()[value])
                elif kind == "row":
                    progress.row(value["case"])
                elif kind == "ready":
                    progress.ready()
                elif kind == "fault":
                    if progress.terminal:
                        raise ValueError("Fault after readiness")
                elif kind not in ("event", "metadata") or progress.terminal:
                    raise ValueError("Unexpected native message")
            except (ValueError, TypeError, KeyError):
                reason = "internal_error"
                break
            consume(kind, value, current)
            if kind in ("ready", "fault"):
                try:
                    child.stdin.write(b"STOP\n")
                    child.stdin.flush()
                except (BrokenPipeError, OSError):
                    reason = "cleanup_failed"
                    break
        if reason is not None:
            stop_readers.set()
            try:
                child.stdin.write(b"STOP\n")
                child.stdin.flush()
            except (BrokenPipeError, OSError):
                stopped = True  # A missing cooperative acknowledgement is never credited.
            try:
                child.wait(timeout=1)  # Cooperative only this owned child, before retirement.
            except subprocess.TimeoutExpired:
                child.terminate()
                stopped = True
        try:
            code = child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            stopped, code, reason = True, child.wait(timeout=2), "timeout"
        for reader in readers:
            reader.join(timeout=2)
        if broken.is_set():
            reason = "privacy_refused"
        if any(reader.is_alive() for reader in readers):
            reason = "cleanup_failed"
        return {
            "exit": code,
            "retired": worker_completed(
                code, stopped, reason, not any(reader.is_alive() for reader in readers), broken.is_set()
            ),
            "case": current,
            "reason": reason,
            "caseDeadline": case_deadline,
        }
    finally:
        stop_readers.set()
        child.stdin.close()
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=2)
        for reader in readers:
            reader.join(timeout=2)


def main(environment=None):
    """Run the explicit diagnostic only on its source-bound hosted push."""
    import time

    environment = dict(os.environ) if environment is None else dict(environment)
    started = time.monotonic()
    rows = {
        case: case_row(
            case, "UNEXECUTED", "ordinary_token_required" if case in ORDINARY_ONLY else "platform_ineligible"
        )
        for case in CASE_IDS
    }
    facts = dict.fromkeys(FACT_KEYS, False)
    metadata = {
        "applicationHead": None,
        "observerHead": None,
        "runId": None,
        "job": "probe",
        "attempt": None,
        "python": None,
        "build": None,
        "filesystem": "UNKNOWN",
        "token": {
            "system": None,
            "effective": "UNKNOWN",
            "elevated": None,
            "elevationType": "UNKNOWN",
            "integrity": "UNKNOWN",
            "administrators": "UNKNOWN",
            "privileges": dict.fromkeys(
                ("backup", "restore", "takeOwnership", "debug", "manageVolume", "createSymlink"), "UNKNOWN"
            ),
        },
        "hashes": dict.fromkeys(
            (
                "observer",
                "controls",
                "abi",
                "workflow",
                "manifest",
                "compiler",
                "headers",
                "kernel32",
                "advapi32",
                "ntdll",
                "signatureVerifier",
                "git",
            )
        ),
        "packages": {
            label: {
                "verified": False,
                "canonicalBytes": False,
                "headersVerified": False,
                "signatureVerification": "UNEXECUTED",
                "size": None,
            }
            for label in ("wdk", "sdk-x64", "sdk")
        },
        "abi": {"positive": None, "negative": None, "marker": False, "calls": 0},
    }
    events, state = [], {}
    if not admitted(environment, sys.platform, sys.version_info[:2], struct.calcsize("P") * 8):
        # This path performs no file access, child dispatch, ctypes import or DLL load.
        print(encode_result(build_capsule(list(rows.values()), facts), metadata, events).decode("ascii"))
        return 2
    try:
        application = Path(environment["GITHUB_WORKSPACE"])
        observer = application / ".windows-anchored-observer"
        if not application.is_absolute() or Path(__file__).absolute() != observer / SOURCE_PATHS["observer"]:
            raise Refused("source_mismatch")
        runner_temp = environment["RUNNER_TEMP"]
        dependency_inputs(runner_temp, {})
        source_hashes = source_guard(application, observer, environment, started + 10)
        metadata.update(
            applicationHead=SOURCE_SHA,
            observerHead=environment["GITHUB_SHA"],
            runId=environment["GITHUB_RUN_ID"],
            attempt=1,
            python=".".join(map(str, sys.version_info[:3])),
        )
        metadata["hashes"].update(source_hashes)
        facts["sourceIntact"] = True
        rows["P01"] = case_row("P01", "PASS", "ok")
        for case in RAM_ONLY:
            rows[case] = ram_policy_case(case)
        settings = {"observer": str(observer), "runnerTemp": runner_temp, "metadata": metadata, "paths": SOURCE_PATHS}
        observed_rows = set()

        def consume(kind, value, current):
            nonlocal metadata
            if kind == "event":
                if len(events) >= 1024:
                    raise Refused("privacy_refused")
                events.append(value)
            elif kind == "row":
                if type(value) is not dict or value.get("case") != current or current in observed_rows:
                    raise Refused("internal_error")
                observed_rows.add(current)
                rows[current] = value
            elif kind == "metadata":
                metadata = value
            elif kind in ("ready", "fault"):
                if kind in state:
                    raise Refused("internal_error")
                state[kind] = value
                metadata = value["metadata"]
            elif kind == "written":
                state["written"] = value

        observed = supervise_worker("--native-child", settings, environment, started + 840, consume)
        diagnostic, ordinary, _ = token_eligibility(metadata["token"])
        facts.update(diagnosticEligible=diagnostic, ordinaryEligible=ordinary)
        profile = "ordinary" if ordinary else "elevatedDiagnostic" if diagnostic else "none"
        if "ready" in state and "fault" not in state and observed["retired"]:
            rows["T01"] = case_row("T01", "PASS", "ok", profile)
            facts.update(cleanupConfirmed=True, outputPrivate=True)
        else:
            failure = state.get("fault", {})
            reason = observed["reason"] or failure.get("reason", "internal_error")
            if observed["case"] not in observed_rows:
                unexecuted = reason in (
                    "missing_sdk",
                    "unsupported_filesystem",
                    "unsupported_tag",
                    "dependency_failed",
                    "abi_failed",
                    "signature_unverified",
                )
                rows[observed["case"]] = case_row(
                    observed["case"], "UNEXECUTED" if unexecuted else "FAIL", reason, profile
                )
            for case in CASE_IDS:
                if case not in observed_rows and case not in RAM_ONLY and case not in ("P01", observed["case"]):
                    rows[case] = case_row(case, "UNEXECUTED", reason)
            # Filesystem residue/forced retirement cannot become a successful teardown.
            facts["cleanupConfirmed"] = bool(failure.get("cleanup")) and observed["retired"]
            rows["T01"] = case_row(
                "T01",
                "UNEXECUTED" if facts["cleanupConfirmed"] else "FAIL",
                reason if facts["cleanupConfirmed"] else "cleanup_failed",
                profile,
            )
        if not ordinary:
            for case in ORDINARY_ONLY:
                rows[case] = case_row(case, "UNEXECUTED", "ordinary_token_required")
        final_deadline = min(
            started + 840, observed["caseDeadline"] if observed["case"] == "T01" else time.monotonic() + 100
        )
        if (
            source_guard(application, observer, environment, min(final_deadline, time.monotonic() + 10))
            != source_hashes
        ):
            raise Refused("source_mismatch")
        if any(metadata["hashes"][key] != value for key, value in source_hashes.items()):
            raise Refused("source_mismatch")
        # External upload verification is deliberately not credited by its producer.
        packet = build_capsule(list(rows.values()), facts)
        payload = encode_result(packet, metadata, events)
        safe = False
        if facts["outputPrivate"] and facts["cleanupConfirmed"] and "ready" in state:
            ready = state["ready"]
            writer_settings = settings | {
                "metadata": metadata,
                "payload": payload.decode("ascii"),
                "proof": ready["proof"],
                "reportIdentity": ready["reportIdentity"],
            }
            written = supervise_worker("--report-child", writer_settings, environment, final_deadline, consume)
            postlude = state.get("written", {})
            safe = written["retired"] and postlude == {"closed": True, "digest": hashlib.sha256(payload).hexdigest()}
            if (
                source_guard(application, observer, environment, min(final_deadline, time.monotonic() + 10))
                != source_hashes
            ):
                safe = False
                facts["sourceIntact"] = False
        if safe:
            output = Path(environment["GITHUB_OUTPUT"])
            if (
                not output.is_absolute()
                or ntpath.commonpath((str(output), runner_temp)).casefold() != runner_temp.casefold()
                or output.parent.name != "_runner_file_commands"
                or re.fullmatch(r"set_output_[0-9a-f-]{36}", output.name, re.ASCII) is None
                or output.is_symlink()
                or output.stat().st_file_attributes & 0x400
            ):
                raise Refused("privacy_refused")
            with output.open("a", encoding="ascii", newline="\n") as stream:
                stream.write("safe_publication=true\n")
            print(
                json.dumps(
                    {
                        "schema": "task155-postlude-v1",
                        "safePublication": True,
                        "sourceIntact": facts["sourceIntact"],
                        "fixtureCleanupConfirmed": facts["cleanupConfirmed"],
                        "capsuleSha256": hashlib.sha256(payload).hexdigest(),
                        "qualified": False,
                        "nativeAcceptance": False,
                        "productionEnabled": False,
                    },
                    separators=(",", ":"),
                )
            )
        else:
            facts["outputPrivate"] = False
            print(encode_result(build_capsule(list(rows.values()), facts), metadata, events).decode("ascii"))
        # All27 rows plus independently verified publication are required; never self-promote.
        return 1
    except BaseException as error:  # noqa: BLE001 -- Outermost privacy boundary emits only validated closed fields.
        reason = error.reason if isinstance(error, Refused) else "internal_error"
        # No raw exception/path/captured text, and no default-ACL output on any failure.
        facts["sourceIntact"] = False
        facts["cleanupConfirmed"] = False
        facts["outputPrivate"] = False
        if rows["P01"]["outcome"] != "PASS" or reason == "source_mismatch":
            rows["P01"] = case_row("P01", "FAIL", reason)
        try:
            print(encode_result(build_capsule(list(rows.values()), facts), metadata, events).decode("ascii"))
        except (ValueError, TypeError, KeyError):
            # If an owned worker violated the closed protocol, discard its untrusted fields.
            fallback = {
                case: case_row(
                    case, "UNEXECUTED", "ordinary_token_required" if case in ORDINARY_ONLY else "internal_error"
                )
                for case in CASE_IDS
            }
            print(
                json.dumps(
                    build_capsule(list(fallback.values()), dict.fromkeys(FACT_KEYS, False)),
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
        return 2


if __name__ == "__main__":
    sys.exit(child_entry(sys.argv[1]) if len(sys.argv) == 2 else main())
