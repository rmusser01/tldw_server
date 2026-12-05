"""Pure Windows-ABI controls: fixed fake APIs, no Windows calls or application IO."""

import ctypes
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def module():
    path = Path(__file__).with_name("windows_storage_capability_probe.py")
    assert path.is_file(), "Capability probe has not been implemented"
    spec = importlib.util.spec_from_file_location("windows_storage_probe_controls", path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


class Function:
    def __init__(self, operation):
        self.operation = operation

    def __call__(self, *args):
        return self.operation(*args)


class Fake:
    """Model only synthetic names/identities while inspecting the real ctypes buffers."""

    def __init__(self, m, fault=None):
        self.m, self.fault = m, fault
        self.next = 20
        self.handles, self.names, self.closed, self.calls = {}, {}, [], []
        self.accesses, self.root_accesses, self.rename_refused = {}, [], False
        self.kernel = SimpleNamespace(
            GetHandleInformation=Function(self.inheritance),
            GetFileInformationByHandleEx=Function(self.query),
            FlushFileBuffers=Function(lambda handle: self.hit("flush") or 1),
            CloseHandle=Function(self.close),
        )
        self.nt = SimpleNamespace(
            NtCreateFile=Function(self.create),
            NtSetInformationFile=Function(self.set_info),
            NtFlushBuffersFile=Function(lambda handle, ios: self.hit("nt_flush") or 0),
        )

    def hit(self, operation):
        self.calls.append(operation)
        if self.fault == operation or (
            self.fault == "late_create" and operation == "create" and self.calls.count("create") == 3
        ):
            raise RuntimeError("PRIVATE-NATIVE-FAULT")

    def create(self, output, access, attributes, ios, allocation, flags, sharing, disposition, options, ea, size):
        self.hit("create")
        oa = ctypes.cast(attributes, ctypes.POINTER(self.m.ObjectAttributes)).contents
        text = oa.ObjectName.contents
        name = ctypes.string_at(text.Buffer, text.Length).decode("utf-16-le")
        assert oa.Length == ctypes.sizeof(oa) and oa.Attributes == 0
        assert not allocation and not ea and size == 0 and sharing == 7
        parent = oa.RootDirectory or 0
        if not parent:
            self.root_accesses.append(access)
            if access & 0x40000000 and self.fault == "root_write_refusal":
                return 0xC0000022
        if parent and disposition == 2 and options & 1 and self.fault == "all_directories_refused":
            return 0xC0000022
        key = (parent, name)
        if disposition == 2 and key in self.names:
            return 0xC0000035
        if disposition == 1 and key not in self.names and parent:
            return 0xC0000022 if self.fault == "missing_access_denied" else 0xC0000034
        if key not in self.names:
            self.names[key] = {"id": self.next, "directory": bool(options & 1), "key": key}
        self.next += 1
        self.handles[self.next] = self.names[key]
        self.accesses[self.next] = access
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = self.next
        return 0

    def inheritance(self, handle, output):
        self.hit("inheritance")
        inherited = self.fault == "inherited" or (
            self.fault == "root_write_inherited"
            and self.handles[handle]["key"][0] == 0
            and self.accesses[handle] & 0x40000000
        )
        ctypes.cast(output, ctypes.POINTER(ctypes.c_uint32))[0] = int(bool(inherited))
        return 1

    def query(self, handle, kind, output, size):
        self.hit("query")
        obj = self.handles[handle]
        if kind == 9:
            view = ctypes.cast(output, ctypes.POINTER(self.m.FileAttributeTagInfo)).contents
            assert size == 8
            reparse = self.fault == "reparse" or (
                self.fault == "root_write_reparse" and obj["key"][0] == 0 and self.accesses[handle] & 0x40000000
            )
            view.FileAttributes = (0x10 if obj["directory"] else 0) | (0x400 if reparse else 0)
            view.ReparseTag = 0xA0000003 if reparse else 0
        else:
            assert kind == 18 and size == 24
            view = ctypes.cast(output, ctypes.POINTER(self.m.FileIdInfo)).contents
            view.VolumeSerialNumber = 7
            view.FileId[0] = obj["id"]
            if obj["key"][0] == 0 and self.accesses[handle] & 0x40000000:
                if self.fault == "root_write_foreign_volume":
                    view.VolumeSerialNumber = 8
                elif self.fault == "root_write_foreign_id":
                    view.FileId[0] += 1
        return 1

    def set_info(self, handle, ios, data, size, kind):
        self.hit("rename" if kind == 10 else "dispose")
        obj = self.handles[handle]
        if kind == 10:
            view = ctypes.cast(data, ctypes.POINTER(self.m.FileRenameInformation)).contents
            assert view.ReplaceIfExists == 0
            assert size == self.m.FileRenameInformation.FileName.offset + view.FileNameLength
            name = ctypes.string_at(
                ctypes.addressof(view) + self.m.FileRenameInformation.FileName.offset, view.FileNameLength
            )
            if name.decode("utf-16-le") == "renamed" and self.fault == "one_rename_refused" and not self.rename_refused:
                self.rename_refused = True
                return 0xC00000BB
            key = (view.RootDirectory, name.decode("utf-16-le"))
            if key in self.names:
                return 0 if self.fault == "replace" else 0xC0000035
            if self.fault != "keep_source":
                del self.names[obj["key"]]
            obj["key"] = key
            self.names[key] = obj
        else:
            assert kind == 13 and size == 1 and ctypes.cast(data, ctypes.POINTER(ctypes.c_uint8))[0] == 1
            obj["delete"] = True
        return 0

    def close(self, handle):
        self.closed.append(handle)
        obj = self.handles.pop(handle)
        if obj.get("delete"):
            self.names.pop(obj["key"], None)
        self.hit("close")
        return 1


def test_windows_fixed_layout_and_relative_rename_buffer():
    m = module()
    assert ctypes.sizeof(m.UnicodeString) == 16 and m.UnicodeString.Buffer.offset == 8
    assert ctypes.sizeof(m.ObjectAttributes) == 48 and m.ObjectAttributes.RootDirectory.offset == 8
    assert ctypes.sizeof(m.IoStatusBlock) == 16 and m.IoStatusBlock.Information.offset == 8
    assert ctypes.sizeof(m.FileIdInfo) == 24 and ctypes.sizeof(m.FileAttributeTagInfo) == 8
    view, size = m.rename_buffer(23, "literal_child")
    assert view.ReplaceIfExists == 0 and view.RootDirectory == 23
    assert view.FileNameLength == 26 and size == 20 + 26


@pytest.mark.parametrize("name", ("", ".", "..", "a/b", "a\\b", "a:b", "x\0y", "é", "a" * 65, None))
def test_literal_children_refuse_before_native_call(name):
    m = module()
    with pytest.raises(ValueError):
        m.rename_buffer(23, name)


@pytest.mark.parametrize("status,expected", ((0, True), (0xC0000035, False), (-1073741771, False), (0x103, False)))
def test_ntstatus_never_credits_error_or_pending(status, expected):
    assert module().completed(status) is expected


def test_actual_argument_builders_and_collision_identity_survive_the_complete_fake_flow():
    m = module()
    fake = Fake(m)
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert not fake.handles and len(fake.closed) == len(set(fake.closed))
    assert not api.failed
    assert any(x["phase"] == "collision_preserved" and x["flag"] is True for x in log.events)
    assert any(x["phase"] == "renamed_identity" and x["flag"] is True for x in log.events)
    assert "PRIVATE" not in json.dumps(log.events)
    assert fake.nt.NtCreateFile.restype is ctypes.c_int32 and len(fake.nt.NtCreateFile.argtypes) == 11


@pytest.mark.parametrize(
    "fault", ("inheritance", "query", "rename", "dispose", "flush", "nt_flush", "close", "late_create")
)
def test_all_obtained_handles_retire_when_a_native_seam_faults(fault):
    m = module()
    fake = Fake(m, fault)
    api = m.Native(fake.kernel, fake.nt, m.Receipts(), last_error=lambda: 5)
    with pytest.raises(RuntimeError, match="PRIVATE-NATIVE-FAULT") if fault != "close" else nullcontext():
        m.probe(api, "\\??\\C:\\private\\synthetic")
    assert not fake.handles
    assert len(fake.closed) == len(set(fake.closed))
    if fault == "close":
        assert api.failed


@pytest.mark.parametrize("operation", ("rename", "remove", "flush"))
def test_unowned_handles_refuse_before_native_dispatch(operation):
    m = module()
    fake = Fake(m)
    api = m.Native(fake.kernel, fake.nt, m.Receipts(), last_error=lambda: 5)
    with pytest.raises(ValueError, match="owned"):
        if operation == "rename":
            api.rename(23, 24, "literal_child", "root", "rename")
        elif operation == "remove":
            api.remove(23, "root")
        else:
            api.flush(23, "root", "after_create")
    assert fake.calls == []


def test_access_denial_never_counts_as_confirmed_removal():
    m = module()
    fake = Fake(m, "missing_access_denied")
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert api.failed
    assert not any(x["phase"] == "removed" and x["flag"] is True for x in log.events)


def test_unexpected_success_on_occupied_rename_never_qualifies_collision_semantics():
    m = module()
    fake = Fake(m, "replace")
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert api.failed and not fake.handles
    assert not any(x["phase"] == "collision_preserved" and x["flag"] is True for x in log.events)


def test_rename_does_not_credit_a_second_name_when_the_old_name_survives():
    m = module()
    fake = Fake(m, "keep_source")
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert api.failed
    assert any(x["phase"] == "old_name_absent" and x["flag"] is False for x in log.events)


def test_native_status_error_is_retained_without_query_or_handle_adoption():
    m = module()
    fake = Fake(m)
    fake.nt.NtCreateFile = Function(lambda *args: -1073741790)
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert not api.handles and fake.calls == [] and api.cases_attempted == 0
    assert log.events[0]["status"] == 0xC0000022 and log.events[0]["ok"] is False


def test_pending_never_qualifies_synchronous_completion_and_retires_obtained_handles():
    m = module()
    fake = Fake(m)

    def pending(*args):
        fake.create(*args)
        return 0x103

    fake.nt.NtCreateFile = Function(pending)
    api = m.Native(fake.kernel, fake.nt, m.Receipts(), last_error=lambda: 5)
    with pytest.raises(RuntimeError, match="asynchronous"):
        m.probe(api, "\\??\\C:\\private\\synthetic")
    assert api.failed and not fake.handles


@pytest.mark.parametrize("fault", ("inherited", "reparse"))
def test_bad_handle_properties_refuse_further_mutation(fault):
    m = module()
    fake = Fake(m, fault)
    api = m.Native(fake.kernel, fake.nt, m.Receipts(), last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert api.failed and not fake.handles
    assert "rename" not in fake.calls and "dispose" not in fake.calls


def test_false_close_result_is_explicitly_unconfirmed_and_never_success():
    m = module()
    fake = Fake(m)

    def unconfirmed(handle):
        fake.close(handle)
        return 0

    fake.kernel.CloseHandle = Function(unconfirmed)
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert api.failed and api.unconfirmed_closes == len(fake.closed) > 0
    assert not fake.handles
    assert all(not x["ok"] and x["status"] == 5 for x in log.events if x["api"] == "CloseHandle")


@pytest.mark.parametrize(
    "extra", ({"path": "PRIVATE"}, {"status": True}, {"api": "PRIVATE"}, {"count": 99999}, {"case": []})
)
def test_receipts_refuse_private_or_unbounded_fields(extra):
    m = module()
    with pytest.raises(ValueError):
        m.validate({**m.receipt("root", "open", "NtCreateFile", 0, True), **extra})


def test_non_windows_entry_never_loads_native_or_creates_files(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m.sys, "platform", "linux")
    monkeypatch.setattr(m, "load_native", lambda log: pytest.fail("Native load forbidden"))
    assert m.main() == 1
    assert list(tmp_path.iterdir()) == []


def test_native_loader_itself_refuses_non_windows_before_library_access(monkeypatch):
    m = module()
    monkeypatch.setattr(m.sys, "platform", "linux")
    monkeypatch.setattr(
        m.ctypes, "WinDLL", lambda *args, **kwargs: pytest.fail("Native loader forbidden"), raising=False
    )
    with pytest.raises(RuntimeError, match="Windows"):
        m.load_native(m.Receipts())


def test_preexisting_report_directory_is_never_adopted_or_written(tmp_path, monkeypatch):
    m = module()
    report = tmp_path / "windows-storage-capability-metadata"
    report.mkdir()
    marker = report / "existing"
    marker.write_bytes(b"PRIVATE")
    monkeypatch.setattr(m.sys, "platform", "win32")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", m.BRANCH)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setattr(m, "verify_checkout", lambda *args: None)
    monkeypatch.setattr(m, "load_native", lambda log: pytest.fail("Native load forbidden"))
    assert m.main() == 1
    assert list(report.iterdir()) == [marker] and marker.read_bytes() == b"PRIVATE"


def test_main_retains_closed_failure_facts_after_handle_retirement_without_private_text(tmp_path, monkeypatch):
    m = module()
    fake = Fake(m, "rename")
    checked = []
    monkeypatch.setattr(m.sys, "platform", "win32")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", m.BRANCH)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setattr(m, "verify_checkout", lambda *args: checked.append(args))
    monkeypatch.setattr(m, "load_native", lambda log: m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5))
    monkeypatch.setattr(
        m, "tempfile", SimpleNamespace(TemporaryDirectory=lambda **kwargs: nullcontext("C:\\private\\synthetic"))
    )
    assert m.main() == 1
    data = (tmp_path / "windows-storage-capability-metadata/capsule.json").read_text()
    packet = json.loads(data)
    assert packet["probeFailed"] is True and packet["probeComplete"] is False
    assert packet["diagnosticOnly"] is True and packet["nativeAcceptance"] is False
    assert packet["handlesRemaining"] == 0 and packet["unconfirmedCloses"] == 0
    assert not fake.handles and len(checked) == 4
    assert "PRIVATE" not in data and "private" not in data and str(tmp_path) not in data


def test_workflow_is_disjoint_pinned_windows_only_and_never_runs_original_cases():
    m = module()
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/windows-storage-capability-probe.yml").read_text())
    job = workflow["jobs"]["probe"]
    assert job["runs-on"] == "windows-latest" and job["strategy"]["matrix"]["python"] == ["3.12", "3.13"]
    assert job["steps"][0]["with"]["ref"] == m.SOURCE_SHA
    run = next(step["run"] for step in job["steps"] if step.get("name") == "Probe synthetic primitives")
    assert "windows_storage_capability_probe.py" in run and "pytest" not in run and "--reruns" not in run


def test_same_root_write_handle_is_identity_checked_and_observes_both_parent_barriers():
    m = module()
    fake = Fake(m)
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert fake.root_accesses == [0x001000A1, m.ACCESSES["generic_write"]]
    assert api.root_write_available and not api.failed and not fake.handles
    assert any(
        x["case"] == "root_generic_write" and x["phase"] == "root_identity" and x["flag"] is True for x in log.events
    )
    assert {x["phase"] for x in log.events if x["case"] == "root_generic_write" and x["api"] == "FlushFileBuffers"} == {
        "after_create",
        "after_delete",
    }
    assert {
        x["phase"] for x in log.events if x["case"] == "root_generic_write" and x["api"] == "NtFlushBuffersFile"
    } == {"after_create", "after_delete"}


def test_root_write_refusal_is_retained_without_an_access_workaround():
    m = module()
    fake = Fake(m, "root_write_refusal")
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert any(
        x["case"] == "root_generic_write" and x["api"] == "NtCreateFile" and x["status"] == 0xC0000022
        for x in log.events
    )
    assert not api.root_write_available and not api.failed and not fake.handles
    assert not any(
        x["case"] == "root_generic_write" and x["api"] in ("FlushFileBuffers", "NtFlushBuffersFile") for x in log.events
    )
    assert api.cases_attempted == api.cases_reached_final == 6


@pytest.mark.parametrize(
    "fault", ("root_write_foreign_volume", "root_write_foreign_id", "root_write_inherited", "root_write_reparse")
)
def test_root_write_handle_must_match_identity_and_all_existing_properties(fault):
    m = module()
    fake = Fake(m, fault)
    log = m.Receipts()
    api = m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5)
    m.probe(api, "\\??\\C:\\private\\synthetic")
    assert api.failed
    assert not api.root_write_available and not fake.handles and fake.calls.count("create") == 2
    assert not any(
        x["case"] == "root_generic_write" and x["api"] in ("FlushFileBuffers", "NtFlushBuffersFile") for x in log.events
    )


def fake_main_packet(m, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(m.sys, "platform", "win32")
    for key, value in {
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": m.BRANCH,
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SHA": "a" * 40,
        "RUNNER_TEMP": str(tmp_path),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(m, "verify_checkout", lambda *args: None)
    monkeypatch.setattr(m, "load_native", lambda log: m.Native(fake.kernel, fake.nt, log, last_error=lambda: 5))
    monkeypatch.setattr(
        m, "tempfile", SimpleNamespace(TemporaryDirectory=lambda **kwargs: nullcontext("C:\\private\\synthetic"))
    )
    result = m.main()
    return result, json.loads((tmp_path / "windows-storage-capability-metadata/capsule.json").read_text())


@pytest.mark.parametrize("fault,final_count", (("all_directories_refused", 0), ("one_rename_refused", 5)))
def test_all_attempts_never_imply_full_phase_coverage(tmp_path, monkeypatch, fault, final_count):
    m = module()
    result, packet = fake_main_packet(m, Fake(m, fault), tmp_path, monkeypatch)
    assert packet["casesAttempted"] == 6
    assert packet["probeComplete"] is False
    assert packet["casesReachedFinalObservation"] == final_count
    assert packet["attemptsComplete"] is True and packet["probeFailed"] is False and result == 0
    assert packet["nativeAcceptance"] is False
