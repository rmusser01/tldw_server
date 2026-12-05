"""Separate public compile-only Task155 subgate; import starts no runtime."""

import base64
import hashlib
import hmac
import json
import ntpath
import re
import stat
import sys
import time
from collections import Counter
from pathlib import Path
from types import ModuleType

CPP_PATH = "Helper_Scripts/ci/windows_anchored_contract_probe_task155_abi.cpp"
CPP_HASH = "9d0cf981a07494e0b9c1814c2021b1dd1c93614bc280286382f2b1d291048b38"
SOURCE_PATHS = (
    "Helper_Scripts/ci/windows_header_compile_prerequisite_task155.py",
    "Helper_Scripts/ci/test_windows_header_compile_prerequisite_task155.py",
    ".github/workflows/windows-header-compile-prerequisite-task155.yml",
)
MANAGED_HASHES = {
    "Helper_Scripts/ci/windows_package_signature_prerequisite_task155.py": "65d387e4be873a335962f2e4e6fdb82b146148bb3f9f2ca25ef9c2b86d089938",
    "Helper_Scripts/ci/windows_package_signature_prerequisite_task155.ps1": "9582bdb38f7b2dcfb5551d5c7deb5029951b85af61cd6e177af3956301a182b7",
    "Helper_Scripts/ci/test_windows_package_signature_prerequisite_task155.py": "55f18a5d4c8557dee58cfa44d6da46978fc6869687e2255d667388b4d63e7965",
    ".github/workflows/windows-package-signature-prerequisite-task155.yml": "757827880d76cc3754b56a1b558c153d16f5396233efac7e009a0aff9c661176",
}
INCLUDE_VERSION = "10.0.28000.0"
MAX_ENTRIES = 65536
MAX_MEMBER = 16 * 1024**2
MAX_EXPANDED = 1024**3
MAX_TOOL = 100 * 1024**2
MAX_OUTPUT = 65536
WRAPPERS = ("task155_public.cpp", "task155_nt.cpp")
REASONS = frozenset(
    (
        "none",
        "platform_ineligible",
        "source_mismatch",
        "prerequisite_missing",
        "signature_rejected",
        "archive_rejected",
        "header_rejected",
        "compiler_ineligible",
        "compiler_rejected",
        "trace_rejected",
        "input_changed",
        "timeout",
        "capture_overflow",
        "child_failed",
        "cleanup_failed",
        "internal_error",
        "cancelled",
    )
)


class Refused(ValueError):
    """A closed public category, never raw paths, compiler output or exceptions."""

    def __init__(self, reason):
        self.reason = reason if reason in REASONS else "internal_error"
        super().__init__(self.reason)


def _signature_module():
    """Execute only the unchanged hash-bound pure parent bytes, never its main."""
    relative = next(iter(MANAGED_HASHES))
    path = Path(__file__).with_name(ntpath.basename(relative))
    observed = path.lstat()
    if not stat.S_ISREG(observed.st_mode) or getattr(observed, "st_file_attributes", 0) & 0x400:
        raise Refused("source_mismatch")
    with path.open("rb") as stream:
        source = stream.read(262145)
    if len(source) > 262144 or hashlib.sha256(source).hexdigest() != MANAGED_HASHES[relative]:
        raise Refused("source_mismatch")
    module = ModuleType("_task155_current_managed_signature")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


signature = _signature_module()


def _remaining(deadline):
    return signature.seconds_left(deadline, time.monotonic())


def _component(value):
    if (
        not value
        or value in {".", ".."}
        or not value.isascii()
        or len(value.encode("utf-16-le")) // 2 > 255
        or value[-1] in ". "
        or any(ord(char) < 32 or ord(char) > 126 or char in '<>:"/\\|?*' for char in value)
        or re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", value, re.IGNORECASE)
    ):
        raise Refused("header_rejected")
    return value


def windows_path(value):
    """Closed short ordinary drive paths; no response/quote/UNC/ADS spelling."""
    if (
        type(value) is not str
        or not value.isascii()
        or "\x00" in value
        or len(value.encode("utf-16-le")) // 2 > 259
        or re.fullmatch(r"[A-Za-z]:\\.+", value) is None
        or ntpath.normpath(value) != value
    ):
        raise Refused("compiler_ineligible")
    for part in value[3:].split("\\"):
        _component(part)
    return value


def _ordinary(path, *, directory=False):
    observed = path.lstat()
    if stat.S_ISLNK(observed.st_mode) or getattr(observed, "st_file_attributes", 0) & 0x400:
        raise Refused("input_changed")
    if not (stat.S_ISDIR(observed.st_mode) if directory else stat.S_ISREG(observed.st_mode)):
        raise Refused("input_changed")
    return observed


def file_fact(path, cap, deadline):
    """Hash one held regular public file and compare its before/after identity."""
    import os

    _remaining(deadline)
    _ancestors(path.parent)
    before = _ordinary(path)
    if not 0 <= before.st_size <= cap:
        raise Refused("input_changed")
    digest, count = hashlib.sha256(), 0
    with path.open("rb") as stream:
        held = os.fstat(stream.fileno())
        if (held.st_dev, held.st_ino, held.st_size) != (before.st_dev, before.st_ino, before.st_size):
            raise Refused("input_changed")
        while block := stream.read(min(65536, cap + 1 - count)):
            _remaining(deadline)
            count += len(block)
            if count > cap:
                raise Refused("input_changed")
            digest.update(block)
    after = _ordinary(path)
    if count != before.st_size or (after.st_dev, after.st_ino, after.st_size) != (
        before.st_dev,
        before.st_ino,
        before.st_size,
    ):
        raise Refused("input_changed")
    return {"bytes": count, "sha256": digest.hexdigest()}


def archive_snapshot(path, pin, deadline):
    """Return one immutable exact-size/SHA512 snapshot before any ZIP parsing."""
    _remaining(deadline)
    if type(pin) is not dict or type(pin.get("bytes")) is not int or not 0 < pin["bytes"] <= 512 * 1024**2:
        raise Refused("archive_rejected")
    try:
        expected = base64.b64decode(pin["sha512"], validate=True)
    except (ValueError, TypeError, KeyError) as error:
        raise Refused("archive_rejected") from error
    if len(expected) != 64:
        raise Refused("archive_rejected")
    observed = _ordinary(path)
    if observed.st_size != pin["bytes"]:
        raise Refused("archive_rejected")
    with path.open("rb") as stream:
        value = stream.read(pin["bytes"] + 1)
    _remaining(deadline)
    if len(value) != pin["bytes"]:
        raise Refused("archive_rejected")
    digest = hashlib.sha512()
    view = memoryview(value)
    for offset in range(0, len(value), 65536):
        _remaining(deadline)
        digest.update(view[offset : offset + 65536])
    if not hmac.compare_digest(digest.digest(), expected):
        raise Refused("archive_rejected")
    return value


class _SnapshotReader:
    """A seek cursor over immutable bytes, without a second full BytesIO copy."""

    def __init__(self, value):
        self.value, self.position = value, 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset + (self.position if whence == 1 else len(self.value) if whence == 2 else 0)
        if whence not in (0, 1, 2) or position < 0:
            raise ValueError("Invalid public snapshot cursor")
        self.position = position
        return position

    def read(self, size=-1):
        end = len(self.value) if size < 0 else min(len(self.value), self.position + size)
        value = self.value[self.position : end]
        self.position = end
        return value

    def seekable(self):
        return True


def member_parts(member):
    """Validate even ignored ZIP paths/classes before selecting header data."""
    name = member.filename
    original = member.orig_filename
    if (
        type(name) is not str
        or type(original) is not str
        or original != name
        or member.flag_bits & 1
        or "\x00" in original
    ):
        raise Refused("archive_rejected")
    directory = name.endswith("/")
    parts = name[:-1].split("/") if directory else name.split("/")
    if not 1 <= len(parts) <= 32:
        raise Refused("archive_rejected")
    for part in parts:
        _component(part)
    mode = (member.external_attr >> 16) & 0o170000
    dos = member.external_attr & 0xFFFF
    if (
        mode not in ((0, stat.S_IFDIR) if directory else (0, stat.S_IFREG))
        or dos & 0x400
        or (not directory and dos & 0x10)
        or (directory and (member.file_size != 0 or mode == stat.S_IFREG))
    ):
        raise Refused("archive_rejected")
    return tuple(parts), directory


def extract_headers(snapshot, label, output_root, inventory, deadline):
    """Extract exclusive bounded headers from one already verified snapshot."""
    import zipfile

    _remaining(deadline)
    if type(snapshot) is not bytes or label not in signature.LABELS:
        raise Refused("archive_rejected")
    seen, known = set(), {key.casefold() for key in inventory}
    expanded = sum(row["bytes"] for row in inventory.values())
    try:
        with zipfile.ZipFile(_SnapshotReader(snapshot)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ENTRIES:
                raise Refused("archive_rejected")
            for member in entries:
                _remaining(deadline)
                parts, directory = member_parts(member)
                folded = "/".join(parts).casefold()
                if folded in seen:
                    raise Refused("archive_rejected")
                seen.add(folded)
                if directory:
                    continue
                includes = [index for index, part in enumerate(parts) if part.casefold() == "include"]
                if not includes or ntpath.splitext(parts[-1])[1].casefold() not in {
                    ".h",
                    ".hpp",
                    ".inl",
                    ".inc",
                    ".ver",
                }:
                    continue
                if len(includes) != 1 or len(parts) <= includes[0] + 3 or parts[includes[0] + 1] != INCLUDE_VERSION:
                    raise Refused("header_rejected")
                if (
                    member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or not 0 <= member.file_size <= MAX_MEMBER
                ):
                    raise Refused("header_rejected")
                relative = label + "/" + "/".join(parts)
                if relative.casefold() in known:
                    raise Refused("header_rejected")
                if len(inventory) >= MAX_ENTRIES or expanded + member.file_size > MAX_EXPANDED:
                    raise Refused("header_rejected")
                target = output_root.joinpath(label, *parts)
                if len(str(target).encode("utf-16-le")) // 2 > 259:
                    raise Refused("header_rejected")
                current = output_root
                _ordinary(current, directory=True)
                for part in (label, *parts[:-1]):
                    current = current / part
                    if current.exists():
                        _ordinary(current, directory=True)
                    else:
                        current.mkdir()
                        _ordinary(current, directory=True)
                with archive.open(member) as stream:
                    content = stream.read(MAX_MEMBER + 1)
                _remaining(deadline)
                if len(content) != member.file_size:
                    raise Refused("header_rejected")
                with target.open("xb") as output:
                    if output.write(content) != len(content):
                        raise Refused("header_rejected")
                expected = {"label": label, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
                fact = file_fact(target, MAX_MEMBER, deadline)
                if any(fact[key] != expected[key] for key in ("bytes", "sha256")):
                    raise Refused("input_changed")
                inventory[relative] = expected
                known.add(relative.casefold())
                expanded += len(content)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as error:
        raise Refused("archive_rejected") from error


def compiler_inputs(compiler, abi_source, include_roots, tooling_root):
    """Exactly two /Zs /X calls, two units each, and only offset20 ->21."""
    for value in (compiler, abi_source, tooling_root, *include_roots):
        windows_path(value)
    if (
        not 1 <= len(include_roots) <= 8
        or len({ntpath.normcase(path) for path in include_roots}) != len(include_roots)
        or ntpath.basename(compiler).casefold() != "cl.exe"
        or ntpath.basename(abi_source) != ntpath.basename(CPP_PATH)
    ):
        raise Refused("compiler_ineligible")
    spelling = abi_source.replace("\\", "/")
    wrappers = {
        name: f'#define TASK155_PUBLIC {public}\n#include "{spelling}"\n'
        for name, public in zip(WRAPPERS, (1, 0), strict=True)
    }
    common = [compiler, "/nologo", "/Zs", "/X", "/std:c++17", "/D_AMD64_", "/D_WIN32_WINNT=0x0A00", "/showIncludes"]
    includes = [f"/I{path}" for path in include_roots]
    units = [ntpath.join(tooling_root, name) for name in WRAPPERS]
    for path in units:
        windows_path(path)
    return {
        "commands": [common + [f"/DTASK155_EXPECT_NAME_OFFSET={offset}"] + includes + units for offset in (20, 21)],
        "wrappers": wrappers,
    }


def checked_capture(record):
    """Literal registered-child and reader retirement; no truthy coercion."""
    if type(record) is not dict or set(record) != {
        "code",
        "started",
        "stdout",
        "stderrBytes",
        "retired",
        "overflow",
        "ioFailed",
        "timeout",
        "cancelled",
    }:
        raise Refused("child_failed")
    if record["cancelled"] is True:
        raise KeyboardInterrupt
    if record["timeout"] is True:
        raise Refused("timeout")
    if record["overflow"] is True or type(record["stdout"]) is not bytes or len(record["stdout"]) > MAX_OUTPUT:
        raise Refused("capture_overflow")
    if (
        record["started"] is not True
        or record["retired"] is not True
        or any(record[key] is not False for key in ("overflow", "ioFailed", "timeout", "cancelled"))
        or type(record["stderrBytes"]) is not int
        or record["stderrBytes"] != 0
        or type(record["code"]) is not int
        or not -(2**31) <= record["code"] < 2**32
    ):
        raise Refused("child_failed")
    return record["stdout"]


def _trace(raw, paths):
    try:
        text = raw.decode("ascii")
    except UnicodeError as error:
        raise Refused("trace_rejected") from error
    allowed = {ntpath.normcase(path): identity for path, identity in paths.items()}
    if len(allowed) != len(paths):
        raise Refused("trace_rejected")
    traced = Counter()
    for line in text.splitlines():
        if line.startswith("Note: including file:"):
            path = line.removeprefix("Note: including file:").lstrip(" \t")
            windows_path(path)
            identity = allowed.get(ntpath.normcase(path))
            if identity is None:
                raise Refused("trace_rejected")
            traced[identity] += 1
        elif (
            "including file" in line.casefold()
            or line.lstrip().startswith("Note:")
            or line.strip()
            and not (line.strip() in WRAPPERS or re.search(r"(?:fatal error|error|warning) C[0-9]{4}:", line))
        ):
            raise Refused("trace_rejected")
    if traced["abi"] != 2 or not traced["sdk:um:Windows.h"] or not traced["wdk:km:ntifs.h"]:
        raise Refused("trace_rejected")
    return traced


def compiler_proof(positive, negative, bindings):
    """Consume exact commands/trace and the specific offset diagnostic only."""
    expected = compiler_inputs(bindings["compiler"], bindings["abi"], bindings["includeRoots"], bindings["tooling"])
    if bindings["inputs"] != expected:
        raise Refused("input_changed")
    traces = []
    for index, record in enumerate((positive, negative)):
        if (
            type(record) is not dict
            or set(record) != {"arguments", "capture"}
            or record["arguments"] != expected["commands"][index]
        ):
            raise Refused("compiler_rejected")
        raw = checked_capture(record["capture"])
        if (record["capture"]["code"] == 0) != (index == 0):
            raise Refused("compiler_rejected")
        errors = [line for line in raw.splitlines() if re.search(rb"(?:fatal error|error) C[0-9]{4}:", line)]
        if index == 0 and errors:
            raise Refused("compiler_rejected")
        if index == 1 and (
            not 0 < record["capture"]["code"] < 2**31
            or len(errors) != 1
            or re.search(rb"\berror C2338:.*\bTASK155_LINK_NAME_OFFSET\b", errors[0]) is None
        ):
            raise Refused("compiler_rejected")
        traces.append(_trace(raw, bindings["tracePaths"]))
    if traces[0] != traces[1]:
        raise Refused("trace_rejected")
    digest = hashlib.sha256(json.dumps(sorted(traces[0].items()), separators=(",", ":")).encode("ascii")).hexdigest()
    return {"qualified": True, "marker": True, "includeTraceBound": True, "traceDigest": digest}


def _source_bytes(path, deadline):
    _remaining(deadline)
    _ancestors(path.parent)
    _ordinary(path)
    return signature.read_bounded(path, 262144)


def _ancestors(path):
    for ancestor in (path, *path.parents):
        _ordinary(ancestor, directory=True)


def _source_capture(arguments, root, environment, work, retirement):
    value = signature.bounded_process(arguments, None, root, work, retirement, cap=262144, environment=environment)
    if type(value) is dict:
        if value.get("cancelled") is True:
            raise KeyboardInterrupt
        if value.get("timeout") is True:
            raise Refused("timeout")
        if value.get("overflow") is True:
            raise Refused("capture_overflow")
    # The reviewed source-only helper has its separate 262144-byte cap.
    if (
        type(value) is not dict
        or value.get("retired") is not True
        or value.get("started") is not True
        or value.get("code") != 0
        or type(value.get("stdout")) is not bytes
        or len(value["stdout"]) > 262144
        or type(value.get("stderrBytes")) is not int
        or value["stderrBytes"] != 0
        or any(value.get(key) is not False for key in ("overflow", "ioFailed", "timeout", "cancelled"))
    ):
        raise Refused("source_mismatch")
    return value["stdout"]


def source_context(environment, work_deadline, retirement_deadline):
    """Bind both exact checkouts, unchanged verifier and released C++ data."""
    import shutil

    observer, native, runner = (
        Path(environment[key]) for key in ("TASK155_OBSERVER", "TASK155_PIN_ROOT", "RUNNER_TEMP")
    )
    for root in (observer, native, runner):
        if not root.is_absolute():
            raise Refused("source_mismatch")
        _ancestors(root)
    if ntpath.normcase(str(Path(__file__))) != ntpath.normcase(str(observer / SOURCE_PATHS[0])):
        raise Refused("source_mismatch")
    roots = tuple(
        Path(environment[key]) for key in ("PROGRAMFILES", "PROGRAMDATA", "RUNNER_TOOL_CACHE") if environment.get(key)
    )
    git = signature.public_program(shutil.which("git") or "", roots, "git.exe")
    pwsh = signature.public_program(environment["TASK155_PWSH"], roots, "pwsh.exe")
    environment["PSModulePath"] = str(Path(pwsh).parent / "Modules")
    for root, paths in ((observer, (*MANAGED_HASHES, *SOURCE_PATHS)), (native, (signature.PIN_PATH, CPP_PATH))):
        for relative in paths:
            path = root / relative
            _ancestors(path.parent)
            _ordinary(path)
    hashes, pins = signature.source_bindings(observer, native, git, environment, work_deadline, retirement_deadline)
    if hashes != MANAGED_HASHES:
        raise Refused("source_mismatch")
    for relative in SOURCE_PATHS:
        actual = _source_bytes(observer / relative, work_deadline)
        committed = _source_capture(
            [git, "-C", str(observer), "show", f'{environment["GITHUB_SHA"]}:{relative}'],
            observer,
            environment,
            work_deadline,
            retirement_deadline,
        )
        if actual != committed:
            raise Refused("source_mismatch")
        hashes[relative] = hashlib.sha256(actual).hexdigest()
    abi = native / CPP_PATH
    data = _source_bytes(abi, work_deadline)
    committed = _source_capture(
        [git, "-C", str(native), "show", f"{signature.PIN_SOURCE}:{CPP_PATH}"],
        native,
        environment,
        work_deadline,
        retirement_deadline,
    )
    if data != committed or hashlib.sha256(data).hexdigest() != CPP_HASH:
        raise Refused("source_mismatch")
    tool_hashes = {
        label: file_fact(Path(path), MAX_TOOL, work_deadline)["sha256"]
        for label, path in (("git", git), ("pwsh", pwsh))
    }
    return {
        "pins": pins,
        "observer": observer,
        "native": native,
        "runnerTemp": runner,
        "pwsh": pwsh,
        "sourceHashes": hashes,
        "toolHashes": tool_hashes,
        "abi": str(abi),
        "environment": environment,
    }


def _entries(root, maximum, deadline):
    """Bound directory enumeration before sorting and never descend reparse."""
    import os

    _ordinary(root, directory=True)
    values = []
    with os.scandir(root) as entries:
        for entry in entries:
            _remaining(deadline)
            if len(values) >= maximum:
                raise Refused("header_rejected")
            observed = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(observed.st_mode) or getattr(observed, "st_file_attributes", 0) & 0x400:
                raise Refused("input_changed")
            values.append((Path(entry.path), observed))
    return values


def tooling_inventory(root, deadline):
    """Public path/type/identity/size ledger; this is not anchored storage."""
    result, pending = {}, [root]
    while pending:
        directory = pending.pop()
        for path, observed in _entries(directory, MAX_ENTRIES, deadline):
            if len(result) >= MAX_ENTRIES:
                raise Refused("header_rejected")
            relative = path.relative_to(root).as_posix()
            if len(relative.split("/")) > 32:
                raise Refused("header_rejected")
            if stat.S_ISDIR(observed.st_mode):
                kind = "directory"
                pending.append(path)
            elif stat.S_ISREG(observed.st_mode):
                kind = "file"
            else:
                raise Refused("input_changed")
            result[relative] = (kind, observed.st_dev, observed.st_ino, observed.st_size if kind == "file" else 0)
    return result


def compiler_environment(environment, compiler, tooling):
    """Child-only closed Windows minimum; no ambient compiler switches."""
    if any(environment.get(key) for key in ("CL", "_CL_", "INCLUDE", "LIB", "LIBPATH")):
        raise Refused("compiler_ineligible")
    windows_path(compiler)
    windows_path(tooling)
    system = windows_path(environment.get("SYSTEMROOT", ""))
    if ntpath.normcase(environment.get("WINDIR", system)) != ntpath.normcase(system):
        raise Refused("compiler_ineligible")
    return {
        "SYSTEMROOT": system,
        "WINDIR": system,
        "SYSTEMDRIVE": ntpath.splitdrive(system)[0],
        "PATH": ntpath.dirname(compiler) + ";" + ntpath.join(system, "System32"),
        "TEMP": tooling,
        "TMP": tooling,
        "VSLANG": "1033",
    }


def _declared_toolset(value):
    """Exactly one ASCII version, with at most one terminal LF or CRLF."""
    if type(value) is not bytes or not 0 < len(value) <= 128:
        raise Refused("compiler_ineligible")
    raw = value[:-2] if value.endswith(b"\r\n") else value[:-1] if value.endswith(b"\n") else value
    if re.fullmatch(rb"[0-9]+(?:\.[0-9]+){1,3}", raw) is None:
        raise Refused("compiler_ineligible")
    return raw.decode("ascii")


def toolset_declaration(path, deadline):
    """Bind the host's public default/current toolset metadata as actual bytes."""
    windows_path(str(path))
    fact = file_fact(path, 128, deadline)
    value = signature.read_bounded(path, 128)
    _remaining(deadline)
    if len(value) != fact["bytes"] or hashlib.sha256(value).hexdigest() != fact["sha256"]:
        raise Refused("input_changed")
    return {"path": str(path), **fact, "version": _declared_toolset(value)}


def compiler_profile(environment, deadline):
    """One Enterprise installation and its exact declared default toolset."""
    try:
        root = Path(environment.get("PROGRAMFILES", "")) / "Microsoft Visual Studio"
        _ancestors(root)
        installations = []
        for year, observed in _entries(root, 16, deadline):
            if not stat.S_ISDIR(observed.st_mode) or re.fullmatch(r"20[0-9]{2}", year.name) is None:
                continue
            enterprise = year / "Enterprise"
            try:
                enterprise.lstat()
            except FileNotFoundError:
                continue
            _ancestors(enterprise)
            installations.append(enterprise)
        if len(installations) != 1:
            raise Refused("compiler_ineligible")
        enterprise = installations[0]
        declaration = toolset_declaration(
            enterprise / "VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt", deadline
        )
        toolset = enterprise / "VC/Tools/MSVC" / declaration["version"]
        compiler, include = toolset / "bin/Hostx64/x64/cl.exe", toolset / "include"
        windows_path(str(compiler))
        _ancestors(compiler.parent)
        _ancestors(include)
        fact = file_fact(compiler, MAX_TOOL, deadline)
        return compiler, include, fact, declaration
    except OSError as error:
        raise Refused("compiler_ineligible") from error


def header_roles(headers, inventory):
    """Unique package/version/role roots, not a global basename lookup."""
    roles = {}
    requirements = (
        ("sdk", ("um",), ("Windows.h", "winternl.h", "aclapi.h", "sddl.h")),
        ("sdk", ("shared",), ("ntdef.h",)),
        ("sdk", ("ucrt",), ("stdio.h",)),
        ("wdk", ("km",), ("ntifs.h", "wdm.h")),
        ("wdk", ("km", "crt"), ()),
    )
    for label, role, required in requirements:
        candidates = set()
        for relative, record in inventory.items():
            if record["label"] != label:
                continue
            parts = relative.split("/")
            indexes = [i for i, part in enumerate(parts) if part.casefold() == "include"]
            if len(indexes) != 1:
                raise Refused("header_rejected")
            start = indexes[0]
            if parts[start + 1] != INCLUDE_VERSION:
                raise Refused("header_rejected")
            if tuple(part.casefold() for part in parts[start + 2 : start + 2 + len(role)]) == role:
                candidates.add(tuple(parts[: start + 2 + len(role)]))
        if len(candidates) != 1:
            raise Refused("header_rejected")
        prefix = next(iter(candidates))
        for name in required:
            matches = [
                key
                for key in inventory
                if tuple(part.casefold() for part in key.split("/"))
                == tuple(part.casefold() for part in (*prefix, name))
            ]
            if len(matches) != 1:
                raise Refused("header_rejected")
        path = headers.joinpath(*prefix)
        _ordinary(path, directory=True)
        roles[label + ":" + "/".join(role)] = path
    return roles


def prepare_inputs(context, tooling, deadline):
    """Only current verified archives become public headers and two wrappers."""
    initial = tooling_inventory(tooling, deadline)
    expected = {label + ".nupkg" for label in signature.LABELS} | {"public-unsigned-control.nupkg"}
    if set(initial) != expected or any(row[0] != "file" for row in initial.values()):
        raise Refused("archive_rejected")
    headers = tooling / "headers"
    headers.mkdir()
    inventory = {}
    for pin in context["pins"]:
        snapshot = archive_snapshot(tooling / (pin["label"] + ".nupkg"), pin, deadline)
        extract_headers(snapshot, pin["label"], headers, inventory, deadline)
        del snapshot
    roles = header_roles(headers, inventory)
    compiler, vc_include, compiler_fact, declaration = compiler_profile(context["environment"], deadline)
    files = {str(headers / relative): dict(record) for relative, record in inventory.items()}
    msvc = tooling_inventory(vc_include, deadline)
    expanded = sum(record["bytes"] for record in inventory.values())
    count = len(inventory)
    for relative, observed in sorted(msvc.items()):
        _remaining(deadline)
        if observed[0] != "file":
            continue
        count += 1
        if count > MAX_ENTRIES or observed[3] > MAX_MEMBER or expanded + observed[3] > MAX_EXPANDED:
            raise Refused("header_rejected")
        path = vc_include.joinpath(*relative.split("/"))
        windows_path(str(path))
        fact = file_fact(path, MAX_MEMBER, deadline)
        record = {"label": "msvc", **fact}
        files[str(path)] = record
        inventory["msvc/" + relative] = record
        expanded += fact["bytes"]
    include_roots = (
        str(vc_include),
        *(str(roles[key]) for key in ("sdk:um", "sdk:shared", "sdk:ucrt", "wdk:km", "wdk:km/crt")),
    )
    inputs = compiler_inputs(str(compiler), context["abi"], include_roots, str(tooling))
    wrapper_hashes = {}
    for name, text in inputs["wrappers"].items():
        _remaining(deadline)
        value = text.encode("ascii")
        with (tooling / name).open("xb") as output:
            if output.write(value) != len(value):
                raise Refused("input_changed")
        wrapper_hashes[name] = file_fact(tooling / name, 4096, deadline)["sha256"]
        if wrapper_hashes[name] != hashlib.sha256(value).hexdigest():
            raise Refused("input_changed")
    trace_paths = {
        path: "header:"
        + str(
            Path(path).relative_to(vc_include) if record["label"] == "msvc" else Path(path).relative_to(headers)
        ).replace("\\", "/")
        for path, record in files.items()
    }
    for key, filename, identity in (
        ("sdk:um", "Windows.h", "sdk:um:Windows.h"),
        ("wdk:km", "ntifs.h", "wdk:km:ntifs.h"),
    ):
        matches = [path for path in files if ntpath.normcase(path) == ntpath.normcase(str(roles[key] / filename))]
        if len(matches) != 1:
            raise Refused("header_rejected")
        trace_paths[matches[0]] = identity
    trace_paths[context["abi"]] = "abi"
    digest = hashlib.sha256(json.dumps(sorted(inventory.items()), separators=(",", ":")).encode("ascii")).hexdigest()
    return {
        "inputs": inputs,
        "compiler": str(compiler),
        "abi": context["abi"],
        "includeRoots": include_roots,
        "tooling": str(tooling),
        "tracePaths": trace_paths,
        "files": files,
        "compilerFact": compiler_fact,
        "toolsetDeclaration": declaration,
        "compilerHash": compiler_fact["sha256"],
        "headerDigest": digest,
        "headerCount": count,
        "wrapperHashes": wrapper_hashes,
        "environment": compiler_environment(context["environment"], str(compiler), str(tooling)),
    }


def recheck_inputs(context, bindings, deadline):
    """Rehash every candidate header/input; no trace-presence shortcut."""
    for relative, expected in context["sourceHashes"].items():
        if hashlib.sha256(_source_bytes(context["observer"] / relative, deadline)).hexdigest() != expected:
            raise Refused("source_mismatch")
    for relative, digest in ((signature.PIN_PATH, signature.PIN_HASH), (CPP_PATH, CPP_HASH)):
        if hashlib.sha256(_source_bytes(context["native"] / relative, deadline)).hexdigest() != digest:
            raise Refused("source_mismatch")
    if file_fact(Path(bindings["compiler"]), MAX_TOOL, deadline) != bindings["compilerFact"]:
        raise Refused("input_changed")
    declaration = bindings["toolsetDeclaration"]
    if toolset_declaration(Path(declaration["path"]), deadline) != declaration:
        raise Refused("input_changed")
    for path, expected in bindings["files"].items():
        actual = file_fact(Path(path), MAX_MEMBER, deadline)
        if any(actual[key] != expected[key] for key in ("bytes", "sha256")):
            raise Refused("input_changed")
    expected = compiler_inputs(bindings["compiler"], bindings["abi"], bindings["includeRoots"], bindings["tooling"])
    if bindings["inputs"] != expected:
        raise Refused("input_changed")
    for name, value in expected["wrappers"].items():
        actual = file_fact(Path(bindings["tooling"]) / name, 4096, deadline)
        if (
            actual["sha256"] != hashlib.sha256(value.encode("ascii")).hexdigest()
            or actual["sha256"] != bindings["wrapperHashes"][name]
        ):
            raise Refused("input_changed")


def _identity(path):
    observed = _ordinary(path, directory=True)
    if type(observed.st_dev) is not int or type(observed.st_ino) is not int or observed.st_ino <= 0:
        raise Refused("cleanup_failed")
    return observed.st_dev, observed.st_ino


def _returned_retired(value):
    return (
        type(value) is dict
        and set(value)
        == {"code", "started", "stdout", "stderrBytes", "retired", "overflow", "ioFailed", "timeout", "cancelled"}
        and type(value["started"]) is bool
        and value["retired"] is True
        and type(value["stdout"]) is bytes
        and type(value["stderrBytes"]) is int
        and all(type(value[key]) is bool for key in ("overflow", "ioFailed", "timeout", "cancelled"))
        and (type(value["code"]) is int if value["started"] else value["code"] is None)
    )


def capsule(environment):
    """All original/native/profile gates remain literal false."""
    observer = environment.get("GITHUB_SHA", "")
    image_version = environment.get("IMAGEVERSION", "")
    image_family = environment.get("IMAGEOS", "")
    return {
        "schema": "task155-header-compile-prerequisite-v1",
        "observer": observer if type(observer) is str and re.fullmatch(r"[0-9a-f]{40}", observer) else "unbound",
        "pinSource": signature.PIN_SOURCE,
        "applicationReference": signature.APPLICATION_SOURCE,
        "diagnosticOnly": True,
        "publicToolingOnly": True,
        "applicationExecuted": False,
        "completed": False,
        "abiSubgateQualified": False,
        "signatureVerified": False,
        "compilerApproved": False,
        "compilerAuthenticatedByNuget": False,
        "p03Verified": False,
        "ctypesVerified": False,
        "p1PrivacyVerified": False,
        "p04Verified": False,
        "ordinaryEligible": False,
        "nativeAcceptance": False,
        "productionEnabled": False,
        "releaseQualified": False,
        "fullOwnerQualified": False,
        "original54RowsQualified": False,
        "gates": {f"G{index}": False for index in range(1, 7)},
        "targetExecutions": 0,
        "packageManagerInvocations": 0,
        "sources": {},
        "packages": [],
        "toolHashes": {},
        "compilerTrustBasis": "github-hosted-image-public-tooling",
        "imageVersion": (
            image_version
            if type(image_version) is str and re.fullmatch(r"[0-9.]{1,64}", image_version)
            else "unobserved"
        ),
        "imageFamily": (
            image_family if type(image_family) is str and image_family in {"win19", "win22", "win25"} else "unobserved"
        ),
        "compilerHash": None,
        "toolsetVersion": None,
        "toolsetDeclarationHash": None,
        "headerDigest": None,
        "headerCount": 0,
        "wrapperHashes": {},
        "cppHash": CPP_HASH,
        "signatureProof": None,
        "positiveCode": None,
        "negativeCode": None,
        "negativeMarker": False,
        "includeTraceBound": False,
        "traceDigest": None,
        "sourceIntact": False,
        "inputsIntact": False,
        "registeredRuntimeChildrenRetired": False,
        "cleanupConfirmed": False,
        "reason": "internal_error",
        "primaryErrorClass": "none",
        "elapsedMilliseconds": 0,
        "dispatch": {
            phase: {"attempted": False, "returned": False, "started": None, "retired": False}
            for phase in ("signature", "positive", "negative")
        },
    }


def _report(receipt, root, hard_deadline):
    """Publish only a bounded closed capsule; pending bytes are never uploaded."""
    _remaining(hard_deadline)
    output = root / "task155-header-compile-report"
    output.mkdir(exist_ok=False)
    pending, final = output / "capsule.pending", output / "capsule.json"
    encoded = json.dumps(receipt, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(encoded) > MAX_OUTPUT:
        raise Refused("capture_overflow")
    with pending.open("xb") as stream:
        if stream.write(encoded) != len(encoded):
            raise Refused("cleanup_failed")
    _remaining(hard_deadline)
    pending.replace(final)
    try:
        _remaining(hard_deadline)
    except signature.Refused:
        final.unlink()
        raise


def main():
    """One total budget and one owned signature/two compiler sequence."""
    import os

    keys = (
        *signature.ENV_KEYS,
        "TASK155_HEADER_COMPILE",
        "GITHUB_JOB",
        "GITHUB_WORKFLOW_REF",
        "RUNNER_ARCH",
        "IMAGEVERSION",
        "IMAGEOS",
        "CL",
        "_CL_",
        "INCLUDE",
        "LIB",
        "LIBPATH",
    )
    environment = {key: os.environ[key] for key in keys if key in os.environ}
    receipt = capsule(environment)
    if (
        not signature.admitted(environment, sys.platform)
        or sys.maxsize != 2**63 - 1
        or sys.version_info[:2] != (3, 12)
        or environment.get("RUNNER_ARCH") != "X64"
        or environment.get("TASK155_HEADER_COMPILE") != "1"
        or environment.get("GITHUB_JOB") != "header-compile-prerequisite"
        or environment.get("GITHUB_WORKFLOW_REF")
        != "rmusser01/tldw_server/.github/workflows/windows-header-compile-prerequisite-task155.yml@" + signature.BRANCH
    ):
        receipt["reason"] = receipt["primaryErrorClass"] = "platform_ineligible"
        print(json.dumps(receipt, separators=(",", ":")))
        return 2
    import shutil
    import tempfile

    started = time.monotonic()
    work, retirement, hard = started + 174, started + 177, started + 180
    context, tooling, owned, interrupted = None, None, None, False
    dispatch = receipt["dispatch"]

    def invoke(phase, arguments, payload, child_environment):
        _remaining(work)
        if _identity(tooling) != owned:
            raise Refused("input_changed")
        state = dispatch[phase]
        if state["attempted"]:
            raise Refused("child_failed")
        state["attempted"] = True
        value = signature.bounded_process(
            arguments, payload, tooling, work, retirement, cap=MAX_OUTPUT, environment=child_environment
        )
        state["returned"] = True
        state["started"] = value.get("started") if type(value) is dict and type(value.get("started")) is bool else None
        state["retired"] = _returned_retired(value)
        return value

    try:
        context = source_context(environment, work, retirement)
        receipt["sources"], receipt["toolHashes"] = context["sourceHashes"], context["toolHashes"]
        tooling = Path(tempfile.mkdtemp(prefix="task155-header-public-", dir=context["runnerTemp"]))
        owned = _identity(tooling)
        request = signature.child_request(context["pins"], str(tooling), min(177, _remaining(work)))
        value = invoke(
            "signature",
            [
                context["pwsh"],
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(context["observer"] / signature.SOURCE_PATHS[1]),
            ],
            request,
            environment,
        )
        raw = checked_capture(value)
        reply = signature.read_reply(raw, context["pins"])
        if value["code"] != 0:
            raise Refused("signature_rejected")
        receipt["signatureVerified"] = True
        receipt["packages"] = reply["packages"]
        receipt["signatureProof"] = {
            key: reply[key] for key in ("policy", "telemetry", "closure", "controls", "platform")
        }
        receipt["signatureProof"].update(
            assemblyCount=len(reply["assemblies"]),
            assemblyInventoryHash=hashlib.sha256(
                json.dumps(reply["assemblies"], sort_keys=True, separators=(",", ":")).encode("ascii")
            ).hexdigest(),
        )
        if _identity(tooling) != owned:
            raise Refused("input_changed")
        bindings = prepare_inputs(context, tooling, work)
        receipt.update(
            compilerHash=bindings["compilerHash"],
            toolsetVersion=bindings["toolsetDeclaration"]["version"],
            toolsetDeclarationHash=bindings["toolsetDeclaration"]["sha256"],
            headerDigest=bindings["headerDigest"],
            headerCount=bindings["headerCount"],
            wrapperHashes=bindings["wrapperHashes"],
        )
        before = tooling_inventory(tooling, work)
        results = []
        for phase, command in zip(("positive", "negative"), bindings["inputs"]["commands"], strict=True):
            result = invoke(phase, command, None, bindings["environment"])
            checked_capture(result)
            receipt[f"{phase}Code"] = result["code"]
            results.append({"arguments": list(command), "capture": result})
        proof = compiler_proof(*results, bindings)
        receipt.update(
            negativeMarker=proof["marker"],
            includeTraceBound=proof["includeTraceBound"],
            traceDigest=proof["traceDigest"],
        )
        recheck_inputs(context, bindings, work)
        if tooling_inventory(tooling, work) != before:
            raise Refused("input_changed")
        receipt["sourceIntact"] = receipt["inputsIntact"] = True
        receipt["reason"] = "none"
    except (Refused, signature.Refused) as error:
        receipt["reason"] = error.reason
    except KeyboardInterrupt:
        receipt["reason"], interrupted = "cancelled", True
    except (OSError, ValueError, TypeError, RuntimeError, KeyError):
        receipt["reason"] = "internal_error"
    finally:
        receipt["primaryErrorClass"] = receipt["reason"]
        states = [value for value in dispatch.values() if value["attempted"]]
        receipt["registeredRuntimeChildrenRetired"] = all(
            value["returned"] and value["retired"] is True for value in states
        )
        if tooling is None:
            receipt["cleanupConfirmed"] = True
        elif (not states or receipt["registeredRuntimeChildrenRetired"]) and owned is not None:
            try:
                _remaining(hard)
                if _identity(tooling) != owned:
                    raise Refused("cleanup_failed")
                shutil.rmtree(tooling)
                receipt["cleanupConfirmed"] = not tooling.exists()
                _remaining(hard)
            except (OSError, Refused, signature.Refused):
                receipt["cleanupConfirmed"] = False
        if not receipt["cleanupConfirmed"]:
            receipt["reason"] = "cleanup_failed"
        elapsed = time.monotonic() - started
        receipt["elapsedMilliseconds"] = int(elapsed * 1000)
        if elapsed >= 180:
            receipt["reason"] = "timeout"
        receipt["completed"] = receipt["abiSubgateQualified"] = (
            receipt["reason"] == "none"
            and receipt["signatureVerified"] is True
            and receipt["sourceIntact"] is True
            and receipt["inputsIntact"] is True
            and receipt["registeredRuntimeChildrenRetired"] is True
            and receipt["cleanupConfirmed"] is True
            and all(value["started"] is True for value in dispatch.values())
        )
    try:
        if context is not None:
            _report(receipt, context["runnerTemp"], hard)
    except (Refused, signature.Refused) as error:
        receipt["reason"] = "timeout" if error.reason == "timeout" else "cleanup_failed"
        receipt["completed"] = receipt["abiSubgateQualified"] = False
    except (OSError, ValueError, TypeError):
        receipt["reason"] = "cleanup_failed"
        receipt["completed"] = receipt["abiSubgateQualified"] = False
    print(
        json.dumps(
            {
                key: receipt[key]
                for key in (
                    "schema",
                    "completed",
                    "abiSubgateQualified",
                    "reason",
                    "primaryErrorClass",
                    "cleanupConfirmed",
                )
            },
            separators=(",", ":"),
        )
    )
    return 130 if interrupted else 0 if receipt["abiSubgateQualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
