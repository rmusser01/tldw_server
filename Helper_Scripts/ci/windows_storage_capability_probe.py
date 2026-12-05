"""Hosted-only synthetic Windows API observations; never a production storage adapter."""

import ctypes
import json
import ntpath
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE_SHA = "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"
BRANCH = "refs/heads/codex/uat390-391-controlled-qualification-20261203"
U8, U16, U32, I32, HANDLE = ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p


class UnicodeString(ctypes.Structure):
    _fields_ = [("Length", U16), ("MaximumLength", U16), ("Buffer", ctypes.POINTER(U16))]


class ObjectAttributes(ctypes.Structure):
    _fields_ = [
        ("Length", U32),
        ("RootDirectory", HANDLE),
        ("ObjectName", ctypes.POINTER(UnicodeString)),
        ("Attributes", U32),
        ("SecurityDescriptor", HANDLE),
        ("SecurityQualityOfService", HANDLE),
    ]


class _IoStatus(ctypes.Union):
    _fields_ = [("Status", I32), ("Pointer", HANDLE)]


class IoStatusBlock(ctypes.Structure):
    _fields_ = [("Result", _IoStatus), ("Information", ctypes.c_size_t)]


class FileAttributeTagInfo(ctypes.Structure):
    _fields_ = [("FileAttributes", U32), ("ReparseTag", U32)]


class FileIdInfo(ctypes.Structure):
    _fields_ = [("VolumeSerialNumber", ctypes.c_uint64), ("FileId", U8 * 16)]


class FileRenameInformation(ctypes.Structure):
    _fields_ = [("ReplaceIfExists", U8), ("RootDirectory", HANDLE), ("FileNameLength", U32), ("FileName", U16 * 64)]


MODES = {"sync": 0x21, "write_through": 0x23, "open_reparse": 0x200021}
ACCESSES = {"metadata": 0x001101A1, "generic_write": 0xC0110000}
CASES = {"root", "root_metadata", "root_generic_write"} | {f"{mode}_{access}" for mode in MODES for access in ACCESSES}
PHASES = {
    "open",
    "create",
    "inheritance",
    "attributes",
    "identity",
    "root_identity",
    "reopened_identity",
    "collision",
    "collision_preserved",
    "rename",
    "renamed_identity",
    "old_name_absent",
    "removed",
    "directory_removed",
    "remove",
    "close",
    "after_create",
    "after_rename",
    "after_delete",
    "cleanup",
    "fault",
}
APIS = {
    "NtCreateFile",
    "GetHandleInformation",
    "GetFileInformationByHandleEx",
    "NtSetInformationFile",
    "FlushFileBuffers",
    "NtFlushBuffersFile",
    "CloseHandle",
    "check",
    "platform",
}


def status_value(value):
    if type(value) is not int or not -(2**31) <= value < 2**32:
        raise ValueError("Invalid native status")
    return value & 0xFFFFFFFF


def completed(status):
    """Only synchronous STATUS_SUCCESS is a completed operation, never STATUS_PENDING."""
    return status_value(status) == 0


def leaf(name):
    if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name, flags=re.ASCII) is None:
        raise ValueError("Invalid literal child")
    return name


def rename_buffer(root, name):
    encoded = leaf(name).encode("utf-16-le")
    if type(root) is not int or not 0 < root < 2**63:
        raise ValueError("Invalid root handle")
    value = FileRenameInformation()
    value.RootDirectory, value.FileNameLength = root, len(encoded)
    ctypes.memmove(ctypes.addressof(value) + FileRenameInformation.FileName.offset, encoded, len(encoded))
    return value, FileRenameInformation.FileName.offset + len(encoded)


def receipt(case, phase, api, status, ok, *, flag=None, count=None):
    return {"case": case, "phase": phase, "api": api, "status": status, "ok": ok, "flag": flag, "count": count}


def validate(value):
    if not isinstance(value, dict) or set(value) != set(receipt("root", "open", "NtCreateFile", 0, True)):
        raise ValueError("Invalid receipt fields")
    if any(type(value[key]) is not str for key in ("case", "phase", "api")):
        raise ValueError("Invalid receipt category type")
    if value["case"] not in CASES or value["phase"] not in PHASES or value["api"] not in APIS:
        raise ValueError("Invalid receipt category")
    if value["status"] is not None and (type(value["status"]) is not int or not 0 <= value["status"] < 2**32):
        raise ValueError("Invalid receipt status")
    if type(value["ok"]) is not bool or (value["flag"] is not None and type(value["flag"]) is not bool):
        raise ValueError("Invalid receipt boolean")
    if value["count"] is not None and (type(value["count"]) is not int or not 0 <= value["count"] <= 1024):
        raise ValueError("Invalid receipt count")
    return value


class Receipts:
    def __init__(self, writer=None):
        self.events, self.writer = [], writer

    def emit(self, case, phase, api, status, ok, **details):
        value = validate(receipt(case, phase, api, status, ok, **details))
        if len(self.events) >= 1024:
            raise ValueError("Receipt cap exceeded")
        self.events.append(value)
        if self.writer is not None:
            self.writer(json.dumps(value, separators=(",", ":")) + "\n")


def signature(function, arguments, result):
    function.argtypes, function.restype = arguments, result
    return function


class Native:
    """Fixed signatures and owned handles, with no arbitrary operation dispatch."""

    def __init__(self, kernel, nt, log, *, last_error):
        self.log, self.last_error = log, last_error
        self.handles, self.identities, self._buffers = [], {}, []
        self.failed = False
        self.unconfirmed_closes, self.cases_attempted, self.last_create_status = 0, 0, None
        self.cases_reached_final, self.root_write_available = 0, False
        pio = ctypes.POINTER(IoStatusBlock)
        self.create_file = signature(
            nt.NtCreateFile,
            [
                ctypes.POINTER(HANDLE),
                U32,
                ctypes.POINTER(ObjectAttributes),
                pio,
                HANDLE,
                U32,
                U32,
                U32,
                U32,
                HANDLE,
                U32,
            ],
            I32,
        )
        self.set_info = signature(nt.NtSetInformationFile, [HANDLE, pio, HANDLE, U32, U32], I32)
        self.nt_flush = signature(nt.NtFlushBuffersFile, [HANDLE, pio], I32)
        self.info = signature(kernel.GetFileInformationByHandleEx, [HANDLE, U32, HANDLE, U32], I32)
        self.inheritance = signature(kernel.GetHandleInformation, [HANDLE, ctypes.POINTER(U32)], I32)
        self.win_flush = signature(kernel.FlushFileBuffers, [HANDLE], I32)
        self.close_handle = signature(kernel.CloseHandle, [HANDLE], I32)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close_since(0)

    def close(self, handle, case):
        self.require_owned(handle, case, "close")
        self.handles.remove(handle)
        try:
            ok = bool(self.close_handle(handle))
            self.failed |= not ok
            self.unconfirmed_closes += int(not ok)
            self.log.emit(case, "close", "CloseHandle", 0 if ok else self.last_error(), ok)
        except Exception:  # noqa: BLE001 -- Attempt every remaining close without replacing the primary fault.
            self.failed = True
            self.unconfirmed_closes += 1

    def close_since(self, offset):
        for handle in self.handles[offset:][::-1]:
            self.close(handle, "root")

    def _boolean(self, result, case, phase, api):
        ok = bool(result)
        self.log.emit(case, phase, api, 0 if ok else status_value(self.last_error()), ok)
        return ok

    def inspect(self, handle, directory, case):
        inherit = U32()
        if not self._boolean(
            self.inheritance(handle, ctypes.byref(inherit)), case, "inheritance", "GetHandleInformation"
        ):
            return None
        self.log.emit(case, "inheritance", "check", None, not bool(inherit.value & 1), flag=not bool(inherit.value & 1))
        if inherit.value & 1:
            self.failed = True
            return None
        tag, identity = FileAttributeTagInfo(), FileIdInfo()
        if not self._boolean(
            self.info(handle, 9, ctypes.byref(tag), ctypes.sizeof(tag)),
            case,
            "attributes",
            "GetFileInformationByHandleEx",
        ):
            return None
        safe = bool(tag.FileAttributes & 0x10) == directory and not tag.FileAttributes & 0x400 and tag.ReparseTag == 0
        self.log.emit(case, "attributes", "check", None, bool(safe), flag=bool(safe))
        if not safe:
            self.failed = True
            return None
        if not self._boolean(
            self.info(handle, 18, ctypes.byref(identity), ctypes.sizeof(identity)),
            case,
            "identity",
            "GetFileInformationByHandleEx",
        ):
            return None
        value = (identity.VolumeSerialNumber, bytes(identity.FileId))
        self.identities[handle] = value
        return value

    def _create(self, parent, name, directory, create, case, mode, access):
        encoded = name.encode("utf-16-le")
        if not 0 < len(encoded) <= 65532 or len(self._buffers) >= 1024:
            raise ValueError("Native argument bound exceeded")
        buffer = ctypes.create_string_buffer(encoded)
        text = UnicodeString(len(encoded), len(encoded), ctypes.cast(buffer, ctypes.POINTER(U16)))
        attributes = ObjectAttributes(ctypes.sizeof(ObjectAttributes), parent, ctypes.pointer(text), 0, None, None)
        ios, result = IoStatusBlock(), HANDLE()
        self._buffers.append((buffer, text, attributes, ios, result))
        options = MODES[mode] if directory else 0x200060
        rights = 0x001000A1 if parent is None and access == "metadata" else ACCESSES[access]
        status = status_value(
            self.create_file(
                ctypes.byref(result),
                rights,
                ctypes.byref(attributes),
                ctypes.byref(ios),
                None,
                0,
                7,
                2 if create else 1,
                options,
                None,
                0,
            )
        )
        self.last_create_status = status
        if result.value:
            self.handles.append(result.value)
        self.log.emit(case, "create" if create else "open", "NtCreateFile", status, completed(status))
        if status == 0x103:
            self.failed = True
            raise RuntimeError("Unexpected asynchronous native completion")
        if not completed(status):
            return None
        if not result.value or self.inspect(result.value, directory, case) is None:
            return None
        return result.value

    def root(self, name, access="metadata"):
        if not isinstance(name, str) or not re.match(r"^\\\?\?\\[A-Za-z]:\\", name) or "\0" in name:
            raise ValueError("Invalid synthetic bootstrap")
        if access not in ACCESSES:
            raise ValueError("Invalid root access profile")
        return self._create(None, name, True, False, f"root_{access}", "sync", access)

    def child(self, parent, name, directory, create, case, mode="sync", access="metadata"):
        if parent not in self.handles or type(directory) is not bool or type(create) is not bool:
            raise ValueError("Invalid owned parent")
        if case not in CASES or mode not in MODES or access not in ACCESSES:
            raise ValueError("Invalid fixed probe case")
        return self._create(parent, leaf(name), directory, create, case, mode, access)

    def rename(self, handle, root, name, case, phase):
        self.require_owned(handle, case, phase)
        self.require_owned(root, case, phase)
        value, size = rename_buffer(root, name)
        ios = IoStatusBlock()
        self._buffers.append((value, ios))
        status = status_value(self.set_info(handle, ctypes.byref(ios), ctypes.byref(value), size, 10))
        self.log.emit(case, phase, "NtSetInformationFile", status, completed(status))
        return status

    def remove(self, handle, case):
        self.require_owned(handle, case, "remove")
        value, ios = U8(1), IoStatusBlock()
        self._buffers.append((value, ios))
        status = status_value(self.set_info(handle, ctypes.byref(ios), ctypes.byref(value), 1, 13))
        self.log.emit(case, "remove", "NtSetInformationFile", status, completed(status))
        self.close(handle, case)  # No query or further NT file operation after disposition.
        return status

    def flush(self, handle, case, phase):
        self.require_owned(handle, case, phase)
        self._boolean(self.win_flush(handle), case, phase, "FlushFileBuffers")
        ios = IoStatusBlock()
        self._buffers.append(ios)
        status = status_value(self.nt_flush(handle, ctypes.byref(ios)))
        self.log.emit(case, phase, "NtFlushBuffersFile", status, completed(status))
        if status == 0x103:
            self.failed = True
            raise RuntimeError("Unexpected asynchronous native completion")

    def named_identity(self, root, name, directory, case, mode="sync", access="metadata"):
        handle = self.child(root, name, directory, False, case, mode, access)
        if handle is None:
            return None
        value = self.identities[handle]
        self.close(handle, case)
        return value

    def check(self, case, phase, value):
        self.log.emit(case, phase, "check", None, bool(value), flag=bool(value))
        self.failed |= not value
        return bool(value)

    def require_owned(self, handle, case, phase):
        if type(handle) is not int or handle not in self.handles or case not in CASES or phase not in PHASES:
            raise ValueError("Invalid owned handle or probe category")

    def absent(self, root, name, case, *, directory=False, mode="sync", access="metadata"):
        handle = self.child(root, name, directory, False, case, mode, access)
        status = self.last_create_status
        if handle is not None:
            self.close(handle, case)
        return handle is None and status == 0xC0000034


def probe(api, root_name):
    with api:
        root = api.root(root_name)
        if root is None:
            return
        write_root = api.root(root_name, "generic_write")
        if api.failed:
            return
        if write_root is not None:
            if not api.check("root_generic_write", "root_identity", api.identities[root] == api.identities[write_root]):
                return
            api.root_write_available = True
        for mode in MODES:
            for access in ACCESSES:
                case = f"{mode}_{access}"
                api.cases_attempted += 1
                mark = len(api.handles)
                try:
                    directory = api.child(root, case, True, True, case, mode, access)
                    if directory is None:
                        continue
                    api.flush(root, "root_metadata", "after_create")
                    if write_root is not None:
                        api.flush(write_root, "root_generic_write", "after_create")
                    if not api.check(
                        case,
                        "reopened_identity",
                        api.named_identity(root, case, True, case, mode, access) == api.identities[directory],
                    ):
                        continue
                    api.flush(directory, case, "after_create")
                    source = api.child(directory, "source", False, True, case, access="generic_write")
                    occupied = api.child(directory, "occupied", False, True, case, access="generic_write")
                    if source is None or occupied is None:
                        continue
                    api.flush(directory, case, "after_create")
                    duplicate = api.child(directory, "occupied", False, True, case, access="generic_write")
                    if duplicate is not None:
                        api.check(case, "collision_preserved", False)
                        continue
                    refusal = api.rename(source, directory, "occupied", case, "collision")
                    preserved = (
                        not completed(refusal)
                        and api.named_identity(directory, "source", False, case) == api.identities[source]
                        and api.named_identity(directory, "occupied", False, case) == api.identities[occupied]
                    )
                    api.check(case, "collision_preserved", preserved)
                    if not preserved or not completed(api.rename(source, directory, "renamed", case, "rename")):
                        continue
                    if not api.check(
                        case,
                        "renamed_identity",
                        api.named_identity(directory, "renamed", False, case) == api.identities[source],
                    ):
                        continue
                    if not api.check(case, "old_name_absent", api.absent(directory, "source", case)):
                        continue
                    api.flush(directory, case, "after_rename")
                    api.remove(source, case)
                    api.remove(occupied, case)
                    api.flush(directory, case, "after_delete")
                    api.check(case, "removed", api.absent(directory, "renamed", case))
                    api.remove(directory, case)
                    api.flush(root, "root_metadata", "after_delete")
                    if write_root is not None:
                        api.flush(write_root, "root_generic_write", "after_delete")
                    api.check(
                        case,
                        "directory_removed",
                        api.absent(root, case, case, directory=True, mode=mode, access=access),
                    )
                    api.cases_reached_final += 1
                finally:
                    api.close_since(mark)


def load_native(log):
    if sys.platform != "win32" or ctypes.sizeof(HANDLE) != 8:
        raise RuntimeError("Windows x64 entry required")
    return Native(
        ctypes.WinDLL("kernel32", use_last_error=True),
        ctypes.WinDLL("ntdll", use_last_error=True),
        log,
        last_error=ctypes.get_last_error,
    )


def verify_checkout(root, expected):
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git source guard unavailable")
    if subprocess.check_output([git, "rev-parse", "HEAD"], cwd=root, text=True, timeout=10).strip() != expected:
        raise ValueError("Source head changed")
    if subprocess.check_output([git, "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True, timeout=10):
        raise ValueError("Tracked source changed")


def main():
    if sys.platform != "win32":
        return 1
    if (
        os.environ.get("GITHUB_EVENT_NAME") != "push"
        or os.environ.get("GITHUB_REF") != BRANCH
        or os.environ.get("GITHUB_RUN_ATTEMPT") != "1"
        or sys.version_info[:2] not in ((3, 12), (3, 13))
    ):
        return 1
    source = Path.cwd()
    observer = Path(__file__).resolve().parents[2]
    published = os.environ.get("GITHUB_SHA", "")
    if re.fullmatch(r"[0-9a-f]{40}", published) is None:
        return 1
    log, failed, api, report_created = Receipts(), False, None, False
    report = Path(os.environ["RUNNER_TEMP"]) / "windows-storage-capability-metadata"
    try:
        verify_checkout(source, SOURCE_SHA)
        verify_checkout(observer, published)
        report.mkdir(mode=0o700)
        report_created = True
        with (report / "receipts.jsonl").open("x", encoding="ascii") as sink:

            def write(line):
                sink.write(line)
                sink.flush()

            log.writer = write
            api = load_native(log)
            with tempfile.TemporaryDirectory(
                prefix="windows-storage-synthetic-", dir=os.environ["RUNNER_TEMP"]
            ) as temporary:
                absolute = ntpath.abspath(temporary)
                drive, _ = ntpath.splitdrive(absolute)
                if re.fullmatch(r"[A-Za-z]:", drive) is None:
                    raise ValueError("Synthetic local drive required")
                probe(api, "\\??\\" + absolute)
            failed |= api.failed
    except Exception:  # noqa: BLE001 -- Diagnostic failure emits no exception values, paths or stack.
        failed = True
    finally:
        for root, expected in ((source, SOURCE_SHA), (observer, published)):
            try:
                verify_checkout(root, expected)
            except Exception:  # noqa: BLE001 -- Independent post-guards revoke diagnostic completion.
                failed = True
        packet = {
            "diagnosticOnly": True,
            "nativeAcceptance": False,
            "probeFailed": failed,
            "attemptsComplete": api is not None and api.cases_attempted == 6 and not failed,
            "probeComplete": api is not None
            and api.cases_reached_final == 6
            and api.root_write_available
            and not failed,
            "events": log.events,
            "handlesRemaining": len(api.handles) if api is not None else 0,
            "unconfirmedCloses": api.unconfirmed_closes if api is not None else 0,
            "casesAttempted": api.cases_attempted if api is not None else 0,
            "casesReachedFinalObservation": api.cases_reached_final if api is not None else 0,
            "rootWriteAvailable": api.root_write_available if api is not None else False,
        }
        if report_created:
            try:
                encoded = json.dumps(packet, separators=(",", ":"))
                if len(encoded) > 262144:
                    raise ValueError("Capsule bound exceeded")
                with (report / "capsule.json").open("x", encoding="ascii") as output:
                    output.write(encoded)
            except (OSError, ValueError):
                failed = True
    return int(failed or not packet["attemptsComplete"])


if __name__ == "__main__":
    raise SystemExit(main())
