"""Pure diagnostic contracts; never start an application, listener or event loop."""

import ast
import importlib.util
import json
import subprocess
import sys
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def driver():
    path = Path(__file__).with_name("windows_tcp_retirement_diagnostic.py")
    assert path.is_file(), "Windows diagnostic has not been implemented"
    spec = importlib.util.spec_from_file_location("windows_tcp_observer_controls", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def inline(coro):
    """Drive only immediate fake awaitables, without constructing an event loop."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    finally:
        coro.close()
    raise AssertionError("Pure fake coroutine unexpectedly suspended")


@pytest.mark.parametrize(
    "change",
    (
        {"url": "PRIVATE"},
        {"phase": "PRIVATE"},
        {"case": "PRIVATE"},
        {"error": "PRIVATE"},
        {"elapsed_s": float("nan")},
        {"duration_s": -1},
        {"count": True},
        {"flag": 1},
        {"status": 600},
        {"errno": "PRIVATE"},
        {"family": "PRIVATE"},
    ),
)
def test_metadata_refuses_unknown_and_noncanonical_values(change):
    module = driver()
    with pytest.raises(ValueError):
        module.validate_event({**module.event("ipv6", "test_begin"), **change})


def test_prefix_roundtrip_and_faulted_output_never_publish_arbitrary_text():
    module = driver()
    value = module.event("ipv6", "test_begin")
    assert module.decode_line(module.encode_line(value)) == value
    with pytest.raises(ValueError):
        module.decode_line("PRIVATE" + module.encode_line(value))
    written = []
    recorder = module.Recorder(written.append, clock=lambda: 0.0)
    recorder.emit("ipv6", "test_begin", url="PRIVATE")
    assert recorder.failed and written == []

    def broken(_value):
        raise OSError("PRIVATE")

    recorder = module.Recorder(broken, clock=lambda: 0.0)
    recorder.emit("ipv6", "test_begin")
    assert recorder.failed
    assert "PRIVATE" not in json.dumps(recorder.events)


@pytest.mark.parametrize("failed", (False, True))
def test_request_context_preserves_arguments_results_error_identity_and_exit(failed):
    module = driver()
    failure = TimeoutError("PRIVATE")
    response = SimpleNamespace(status=200)
    calls, lines = [], []

    class Context:
        async def __aenter__(self):
            calls.append("enter")
            if failed:
                raise failure
            return response

        async def __aexit__(self, *args):
            calls.append(args)
            return False

    context = Context()

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return context

    recorder = module.Recorder(lines.append, clock=lambda: 0.0)
    request = module.observed_request(original, recorder, "ipv6")
    wrapped = request("POST", "http://[::1]:9999/PRIVATE", json={"PRIVATE": "PRIVATE"})
    assert calls == [(("POST", "http://[::1]:9999/PRIVATE"), {"json": {"PRIVATE": "PRIVATE"}})]
    if failed:
        with pytest.raises(TimeoutError) as caught:
            inline(wrapped.__aenter__())
        assert caught.value is failure
    else:
        assert inline(wrapped.__aenter__()) is response
        assert inline(wrapped.__aexit__(None, None, None)) is False
        assert calls[-1] == (None, None, None)
    assert not recorder.failed
    assert "PRIVATE" not in "".join(lines)


def test_broken_observer_still_delegates_and_bindings_restore_on_failure():
    module = driver()
    failure = RuntimeError("PRIVATE")

    def original(*args, **kwargs):
        raise failure

    target = SimpleNamespace(request=original)
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)
    with pytest.raises(RuntimeError) as caught:
        with ExitStack() as stack:
            module.bind(stack, target, "request", module.observed_request(original, recorder, "ipv6"))
            target.request("POST", object())
    assert caught.value is failure
    assert target.request is original


def test_upstream_records_owned_state_before_teardown_and_retains_original_tuple(monkeypatch):
    module = driver()
    lines, order = [], []
    before, after = object(), object()
    pending = {before}
    monkeypatch.setattr(module.asyncio, "all_tasks", lambda: set(pending))
    monkeypatch.setattr(module, "pending_count", lambda baseline: len(pending - baseline))
    value = ("PRIVATE", SimpleNamespace(is_set=lambda: True), SimpleNamespace(is_set=lambda: False), [{}])

    @asynccontextmanager
    async def original(*args, **kwargs):
        order.append((args, kwargs))
        pending.add(after)
        try:
            yield value
        finally:
            order.append("cleanup")
            pending.discard(after)

    recorder = module.Recorder(lines.append, clock=lambda: 0.0)
    wrapped = module.observed_upstream(original, recorder, "strict_deadline", [])

    async def use():
        async with wrapped(hold=True) as actual:
            assert actual is value
            order.append("body")

    inline(use())
    assert order == [((), {"hold": True}), "body", "cleanup"]
    facts = {entry["phase"]: entry for entry in recorder.events}
    assert facts["received"]["flag"] is True and facts["closed"]["flag"] is False
    assert facts["pending_in_context"]["count"] == 1
    assert facts["pending_after"]["count"] == 0
    assert "PRIVATE" not in "".join(lines)


@pytest.mark.parametrize("version", ((3, 12), (3, 13)))
def test_only_the_two_original_windows_cells_are_admitted(version):
    module = driver()
    kwargs = {
        "event": "push",
        "ref": "refs/heads/codex/uat390-391-controlled-qualification-20261203",
        "attempt": "1",
        "platform": "win32",
        "version": version,
    }
    module.admit_context(**kwargs)
    for change in (
        {"platform": "darwin"},
        {"attempt": "2"},
        {"event": "workflow_dispatch"},
        {"ref": "refs/heads/dev"},
        {"version": (3, 11)},
    ):
        with pytest.raises(ValueError):
            module.admit_context(**{**kwargs, **change})


def test_workflow_keeps_exact_three_cases_and_original_profile():
    module = driver()
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/windows-tcp-retirement-diagnostic.yml").read_text())
    job = workflow["jobs"]["transport"]
    assert job["runs-on"] == "windows-latest"
    assert job["strategy"]["matrix"]["python"] == ["3.12", "3.13"]
    assert job["steps"][0]["with"]["ref"] == module.SOURCE_SHA
    run = next(s["run"] for s in job["steps"] if s.get("name") == "Observe the three original cases")
    assert all(node in run for node in module.NODES)
    assert "timeout=300" in run and "timeout_method=thread" in run
    assert "--reruns" not in run


def test_duplicate_original_case_is_refused_before_any_test_call():
    module = driver()
    module.STATE.update(recorder=object())
    items = [SimpleNamespace(nodeid=node) for node in module.NODES]
    with pytest.raises(ValueError):
        module.pytest_collection_modifyitems([*items, items[0]])


def test_clock_fault_does_not_replace_the_original_transport_exception(monkeypatch):
    module = driver()
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)
    primary = ConnectionRefusedError("PRIVATE")

    class Context:
        async def __aenter__(self):
            raise primary

    def broken_clock():
        raise RuntimeError("PRIVATE-CLOCK")

    monkeypatch.setattr(module.time, "monotonic", broken_clock)
    request = module.observed_request(lambda *args: Context(), recorder, "ipv6")
    with pytest.raises(ConnectionRefusedError) as caught:
        inline(request("POST", "http://[::1]/PRIVATE").__aenter__())
    assert caught.value is primary
    assert recorder.failed


def test_hook_installation_fault_still_yields_the_original_test_call():
    module = driver()
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)
    module.STATE.update(recorder=recorder)
    item = SimpleNamespace(nodeid=next(iter(module.NODES)), module=SimpleNamespace(http_client=object()))
    hook = module.pytest_runtest_call(item)
    assert next(hook) is None
    with pytest.raises(StopIteration):
        next(hook)
    assert recorder.failed


def test_unwritable_session_observation_returns_original_session_without_a_leak():
    module = driver()
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)

    class Session:
        __slots__ = ()

        def request(self, *args, **kwargs):
            return None

    session = Session()

    def original():
        return session

    target = SimpleNamespace(create_aiohttp_session=original)
    module.STATE.update(recorder=recorder)
    item = SimpleNamespace(
        nodeid=next(iter(module.NODES)),
        module=SimpleNamespace(http_client=target),
        funcargs={"ipv4_only_server": (0, [])},
    )
    hook = module.pytest_runtest_call(item)
    next(hook)
    try:
        assert target.create_aiohttp_session() is session
    finally:
        with pytest.raises(StopIteration):
            next(hook)
    assert recorder.failed
    assert target.create_aiohttp_session is original


@pytest.mark.parametrize("field", ("status", "errno"))
def test_projection_fault_preserves_original_result_or_error(field):
    module = driver()
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)

    class Response:
        @property
        def status(self):
            raise RuntimeError("PRIVATE")

    class Failure(RuntimeError):
        @property
        def errno(self):
            raise RuntimeError("PRIVATE")

    response, primary = Response(), Failure("PRIVATE")

    class Context:
        async def __aenter__(self):
            if field == "errno":
                raise primary
            return response

    wrapped = module.observed_request(lambda *args: Context(), recorder, "ipv6")("POST", "http://[::1]/PRIVATE")
    if field == "errno":
        with pytest.raises(Failure) as caught:
            inline(wrapped.__aenter__())
        assert caught.value is primary
    else:
        assert inline(wrapped.__aenter__()) is response
    assert recorder.failed


@pytest.mark.parametrize("exitstatus", (0, 1))
def test_missing_receipts_and_publish_fault_never_mask_pytest_failure(tmp_path, monkeypatch, exitstatus):
    module = driver()
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)
    module.STATE.update(recorder=recorder, directory=tmp_path, root=tmp_path, outcomes={})
    monkeypatch.setattr(module, "verify_source", lambda root: None)
    monkeypatch.setattr(module, "verify_observer", lambda: None)

    def fail(*args, **kwargs):
        raise OSError("PRIVATE")

    monkeypatch.setattr(module, "publish", fail)
    session = SimpleNamespace(exitstatus=exitstatus)
    module.pytest_sessionfinish(session, exitstatus)
    assert recorder.failed
    assert session.exitstatus == (exitstatus or 1)


def test_server_callback_preserves_objects_return_and_exception(monkeypatch):
    module = driver()
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)
    reader, writer, task, server = object(), object(), object(), object()
    monkeypatch.setattr(module.asyncio, "current_task", lambda: task)
    callbacks, connections, calls = [], [], []

    async def original_start(callback, *args, **kwargs):
        callbacks.append(callback)
        calls.append((args, kwargs))
        return server

    primary = RuntimeError("PRIVATE")

    async def handler(actual_reader, actual_writer):
        assert actual_reader is reader and actual_writer is writer
        raise primary

    observed = module.observed_start_server(original_start, recorder, "raw_disconnect", connections)
    assert inline(observed(handler, "127.0.0.1", 0)) is server
    assert calls == [(("127.0.0.1", 0), {})]
    with pytest.raises(RuntimeError) as caught:
        inline(callbacks[0](reader, writer))
    assert caught.value is primary
    assert connections == [(reader, writer, task)]


def test_actual_iocp_accept_rearms_listener_task_and_retirement_keeps_product_leak_visible(monkeypatch):
    """Execute only two stdlib methods against fake IOCP/futures; no socket or loop."""
    from asyncio import proactor_events

    module = driver()
    source = Path(module.asyncio.__file__).with_name("windows_events.py").read_text()
    tree = ast.parse(source)
    proactor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "IocpProactor")
    accept = next(node for node in proactor.body if isinstance(node, ast.FunctionDef) and node.name == "accept")
    tasks = []

    class Future:
        def __init__(self):
            self.finished = False
            self.error = None
            self.callbacks = []

        def __await__(self):
            if not self.finished:
                yield self
            if self.error is not None:
                raise self.error
            return client, ("127.0.0.1", 1234)

        def result(self):
            if self.error is not None:
                raise self.error
            return client, ("127.0.0.1", 1234)

        def add_done_callback(self, callback):
            self.callbacks.append(callback)

        def finish(self):
            self.finished = True
            for callback in tuple(self.callbacks):
                callback(self)

        def cancel(self):
            self.error = module.asyncio.CancelledError()
            self.finish()

    class Task:
        def __init__(self, coro):
            self.coro = coro
            self.finished = False
            tasks.append(self)
            self.advance()

        def advance(self):
            try:
                future = self.coro.send(None)
                future.add_done_callback(lambda _: self.advance())
            except (StopIteration, module.asyncio.CancelledError):
                self.finished = True

        def done(self):
            return self.finished

    class Socket:
        family = 2
        closed = False

        def fileno(self):
            return -1 if self.closed else 4

        def close(self):
            self.closed = True

    client, listener = Socket(), Socket()
    namespace = {
        "NULL": None,
        "_overlapped": SimpleNamespace(Overlapped=lambda value: SimpleNamespace(AcceptEx=lambda *args: None)),
        "tasks": SimpleNamespace(ensure_future=lambda coro, loop: Task(coro)),
        "exceptions": module.asyncio.exceptions,
    }
    # Exact installed stdlib method, fixed fake globals; no environment/user code.
    exec(compile(ast.Module(body=[accept], type_ignores=[]), "stdlib-iocp-accept", "exec"), namespace)

    class Proactor:
        _loop = None
        _register_with_iocp = staticmethod(lambda listener: None)
        _get_accept_socket = staticmethod(lambda family: client)
        _register = staticmethod(lambda *args: Future())
        _stop_serving = staticmethod(lambda listener: None)
        accept = namespace["accept"]

    class Loop:
        _debug = False
        _proactor = Proactor()

        def __init__(self):
            self._accept_futures = {}

        is_closed = staticmethod(lambda: False)
        call_soon = staticmethod(lambda callback: callback())
        _make_socket_transport = staticmethod(lambda *args, **kwargs: None)

    loop = Loop()
    proactor_events.BaseProactorEventLoop._start_serving(loop, object, listener)
    before = set(tasks)
    loop._accept_futures[4].finish()
    monkeypatch.setattr(module.asyncio, "all_tasks", lambda: set(tasks))
    assert module.pending_count(before) == 1
    with pytest.raises(AssertionError):
        assert not [task for task in set(tasks) - before if not task.done()]
    proactor_events.BaseProactorEventLoop._stop_serving(loop, listener)
    assert module.pending_count(before) == 0

    # A distinct pending product task is never exempted by coroutine/name.
    class ProductTask:
        def done(self):
            return False

    product = ProductTask()
    monkeypatch.setattr(module.asyncio, "all_tasks", lambda: {*tasks, product})
    assert module.pending_count(before) == 1


@pytest.mark.parametrize(
    "ini_method,cli_method,cli_timeout,env_timeout,refused",
    (
        ("thread", None, None, None, False),
        ("signal", None, None, None, True),
        ("thread", "signal", None, None, True),
        ("thread", None, 299, None, True),
        ("thread", None, None, "299", True),
        ("signal", "thread", 300, "299", False),
    ),
)
def test_actual_configuration_preserves_original_effective_windows_profile(
    tmp_path, monkeypatch, ini_method, cli_method, cli_timeout, env_timeout, refused
):
    module = driver()
    output = tmp_path / "metadata"
    monkeypatch.setenv("WINDOWS_TCP_REPORT_DIR", str(output))
    monkeypatch.delenv("PYTEST_TIMEOUT", raising=False)
    if env_timeout is not None:
        monkeypatch.setenv("PYTEST_TIMEOUT", env_timeout)
    monkeypatch.setattr(module, "admit_context", lambda **kwargs: None)
    monkeypatch.setattr(module, "verify_source", lambda root: None)
    monkeypatch.setattr(module, "verify_observer", lambda: None)
    ini = {"timeout": "300", "timeout_method": ini_method}
    options = {"timeout": cli_timeout, "timeout_method": cli_method}
    config = SimpleNamespace(getini=ini.__getitem__, getoption=options.__getitem__)
    if refused:
        with pytest.raises(ValueError):
            module.pytest_configure(config)
        assert not output.exists()
    else:
        module.pytest_configure(config)
        assert module.STATE["directory"] == output
        if "fd" in module.STATE:
            module.os.close(module.STATE.pop("fd"))


def test_phase_receipts_survive_pytest_fd_capture(tmp_path, monkeypatch, capfd):
    module = driver()
    output = tmp_path / "metadata"
    monkeypatch.setenv("WINDOWS_TCP_REPORT_DIR", str(output))
    monkeypatch.delenv("PYTEST_TIMEOUT", raising=False)
    monkeypatch.setattr(module, "admit_context", lambda **kwargs: None)
    monkeypatch.setattr(module, "verify_source", lambda root: None)
    monkeypatch.setattr(module, "verify_observer", lambda: None)
    config = SimpleNamespace(
        getini={"timeout": "300", "timeout_method": "thread"}.__getitem__, getoption=lambda key: None
    )
    module.pytest_configure(config)
    try:
        module.STATE["recorder"].emit("ipv6", "test_begin")
        packets = (output / "phases.txt").read_text().splitlines(keepends=True)
        assert len(packets) == 1 and module.decode_line(packets[0])["phase"] == "test_begin"
        assert module.PREFIX not in capfd.readouterr().out
    finally:
        if "fd" in module.STATE:
            module.os.close(module.STATE.pop("fd"))


def test_frozen_windows_owners_keep_core_utils_at_300_thread():
    module = driver()
    root = Path(__file__).resolve().parents[2]
    git = module.shutil.which("git")
    if git is None:
        raise RuntimeError("Frozen owner source check requires Git")
    ci = yaml.safe_load(
        subprocess.check_output(
            [git, "show", f"{module.SOURCE_SHA}:.github/workflows/ci.yml"], cwd=root, text=True, timeout=10
        )
    )
    project = subprocess.check_output(
        [git, "show", f"{module.SOURCE_SHA}:pyproject.toml"], cwd=root, text=True, timeout=10
    )
    assert 'timeout = 300\ntimeout_method = "thread"' in project
    job312 = ci["jobs"]["full-suite-windows-312-shards"]
    job313 = ci["jobs"]["full-suite-windows-313-release-shards"]
    run312 = next(step["run"] for step in job312["steps"] if step.get("name") == "Run OS shard tests")
    run313 = next(step["run"] for step in job313["steps"] if step.get("name") == "Run release OS shard tests")
    assert 'if [ "$SHARD_NAME" = "research-websearch" ]; then' in run312
    assert run312.count("timeout-method=thread") == 1 and "timeout_method=" not in run312
    assert "-o timeout_method=${{ runner.os == 'Windows' && 'thread' || 'signal' }}" in run313


def test_source_and_observer_guards_bind_hashes_and_published_head(tmp_path, monkeypatch):
    import hashlib

    module = driver()
    calls = []
    monkeypatch.setattr(module, "verify_git", lambda root, expected: calls.append((root, expected)))
    path = tmp_path / "fixture.py"
    path.write_bytes(b"fixed control source\n")
    monkeypatch.setattr(module, "SOURCE_HASHES", {"fixture.py": hashlib.sha256(path.read_bytes()).hexdigest()})
    module.verify_source(tmp_path)
    assert calls == [(tmp_path, module.SOURCE_SHA)]
    path.write_bytes(b"changed control source\n")
    with pytest.raises(ValueError):
        module.verify_source(tmp_path)
    monkeypatch.setenv("GITHUB_SHA", "f" * 40)
    module.verify_observer()
    assert calls[-1] == (Path(module.__file__).resolve().parents[2], "f" * 40)
    monkeypatch.setenv("GITHUB_SHA", "PRIVATE")
    with pytest.raises(ValueError):
        module.verify_observer()


@pytest.mark.parametrize(
    ("field", "number", "accepted"),
    (
        ("elapsed_s", 900, True),
        ("elapsed_s", 1200.001, False),
        ("duration_s", 600, True),
        ("duration_s", 600.001, False),
    ),
)
def test_session_elapsed_and_call_duration_have_distinct_closed_caps(field, number, accepted):
    module = driver()
    value = module.event("ipv6", "test_begin", **{field: number})
    if accepted:
        assert module.decode_line(module.encode_line(value)) == value
    else:
        with pytest.raises(ValueError):
            module.encode_line(value)


@pytest.mark.parametrize("operation", ("fsync", "close"))
def test_phase_sink_fault_is_reflected_in_the_final_capsule(tmp_path, monkeypatch, operation):
    module = driver()
    fd = module.os.open(tmp_path / "phases.txt", module.os.O_WRONLY | module.os.O_CREAT | module.os.O_EXCL, 0o600)
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)
    module.STATE.update(recorder=recorder, fd=fd, directory=tmp_path, root=tmp_path, outcomes=dict.fromkeys(range(9)))
    monkeypatch.setattr(module, "verify_source", lambda root: None)
    monkeypatch.setattr(module, "verify_observer", lambda: None)
    original = getattr(module.os, operation)
    faulted = False

    def fail_phase_operation(actual_fd):
        nonlocal faulted
        if actual_fd == fd and not faulted:
            faulted = True
            if operation == "close":
                original(actual_fd)
            raise OSError("PRIVATE")
        return original(actual_fd)

    monkeypatch.setattr(module.os, operation, fail_phase_operation)
    session = SimpleNamespace(exitstatus=0)
    module.pytest_sessionfinish(session, 0)
    packet = json.loads((tmp_path / "capsule.json").read_bytes())
    assert packet["observer_failed"] is True
    assert packet["native_acceptance"] is False
    assert recorder.failed and session.exitstatus == 1 and "fd" not in module.STATE
    with pytest.raises(OSError):
        module.os.fstat(fd)


def test_capsule_publish_is_exclusive_and_nonsecret(tmp_path):
    module = driver()
    packet = {
        "diagnostic_only": True,
        "native_acceptance": False,
        "events": [module.event("ipv6", "test_begin")],
    }
    module.publish(tmp_path, packet)
    assert json.loads((tmp_path / "capsule.json").read_bytes()) == packet
    with pytest.raises(FileExistsError):
        module.publish(tmp_path, packet)


def test_phase_appends_complete_short_writes_and_refuse_unvalidated_text(tmp_path, monkeypatch):
    module = driver()
    path = tmp_path / "phases.txt"
    fd = module.os.open(path, module.os.O_WRONLY | module.os.O_CREAT | module.os.O_EXCL, 0o600)
    real_write = module.os.write
    writes = []

    def short_write(actual_fd, data):
        writes.append(len(data))
        return real_write(actual_fd, data[:3])

    monkeypatch.setattr(module.os, "write", short_write)
    line = module.encode_line(module.event("ipv6", "test_begin"))
    try:
        module.append_phase(fd, line)
        before = list(writes)
        with pytest.raises(ValueError):
            module.append_phase(fd, "PRIVATE\n")
        assert writes == before and len(writes) > 1
    finally:
        module.os.close(fd)
    assert path.read_text() == line


def test_final_guard_and_publish_failures_still_close_owned_phase_handle(tmp_path, monkeypatch):
    module = driver()
    fd = module.os.open(tmp_path / "phases.txt", module.os.O_WRONLY | module.os.O_CREAT | module.os.O_EXCL, 0o600)
    recorder = module.Recorder(lambda line: None, clock=lambda: 0.0)
    module.STATE.update(recorder=recorder, fd=fd, directory=tmp_path, root=tmp_path, outcomes={})
    checked = []

    def first_guard(root):
        checked.append("source")
        raise ValueError("PRIVATE")

    def second_guard():
        checked.append("observer")

    def fail_publish(*args, **kwargs):
        raise OSError("PRIVATE")

    monkeypatch.setattr(module, "verify_source", first_guard)
    monkeypatch.setattr(module, "verify_observer", second_guard)
    monkeypatch.setattr(module, "publish", fail_publish)
    session = SimpleNamespace(exitstatus=1)
    module.pytest_sessionfinish(session, 1)
    assert checked == ["source", "observer"] and session.exitstatus == 1
    assert recorder.failed and "fd" not in module.STATE
    with pytest.raises(OSError):
        module.os.fstat(fd)


@pytest.fixture
def frozen_tcp_sources():
    """Read only the frozen Git blobs; never import or execute target test code."""
    module = driver()
    root = Path(__file__).resolve().parents[2]
    git = module.shutil.which("git")
    assert git is not None
    sources = {}
    for path, expected in module.SOURCE_HASHES.items():
        data = subprocess.check_output([git, "show", f"{module.SOURCE_SHA}:{path}"], cwd=root, timeout=10)
        assert module.hashlib.sha256(data).hexdigest() == expected
        assert b"\r" not in data
        sources[path] = data
    return sources


@pytest.mark.parametrize("form", ["lf", "crlf"])
def test_source_guard_admits_only_exact_frozen_serializations(tmp_path, monkeypatch, frozen_tcp_sources, form):
    module = driver()
    checked = []
    monkeypatch.setattr(module, "verify_git", lambda root, head: checked.append((root, head)))
    for path, data in frozen_tcp_sources.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data if form == "lf" else data.replace(b"\n", b"\r\n"))

    module.verify_source(tmp_path)

    assert checked == [(tmp_path, module.SOURCE_SHA)]


@pytest.mark.parametrize("form", ["lf", "crlf"])
@pytest.mark.parametrize("changed", [0, 1])
def test_source_guard_refuses_changed_bytes_in_each_frozen_file(
    tmp_path, monkeypatch, frozen_tcp_sources, form, changed
):
    module = driver()
    monkeypatch.setattr(module, "verify_git", lambda _root, _head: None)
    for index, (path, data) in enumerate(frozen_tcp_sources.items()):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = data if form == "lf" else data.replace(b"\n", b"\r\n")
        target.write_bytes(raw + b" " if index == changed else raw)

    with pytest.raises(ValueError, match="Original TCP test source changed"):
        module.verify_source(tmp_path)


@pytest.mark.parametrize("fault", ["head", "dirty"])
def test_source_guard_keeps_head_and_dirty_checks_before_reading_files(tmp_path, monkeypatch, fault):
    module = driver()
    calls = []
    monkeypatch.setattr(module.shutil, "which", lambda _name: "git")

    def output(args, **kwargs):
        calls.append((args, kwargs))
        if args[1] == "rev-parse":
            return "0" * 40 if fault == "head" else module.SOURCE_SHA
        return " M source.py"

    monkeypatch.setattr(module.subprocess, "check_output", output)
    with pytest.raises(ValueError, match="Diagnostic checkout changed"):
        module.verify_source(tmp_path)

    assert calls[0][0] == ["git", "rev-parse", "HEAD"]
    assert len(calls) == (1 if fault == "head" else 2)
    assert all(kwargs == {"cwd": tmp_path, "text": True, "timeout": 10} for _args, kwargs in calls)
    if fault == "dirty":
        assert calls[1][0] == ["git", "status", "--porcelain", "--untracked-files=no"]


def test_both_source_forms_are_independently_pinned_to_the_frozen_git_blobs(frozen_tcp_sources):
    module = driver()
    assert set(module.SOURCE_CRLF_HASHES) == set(module.SOURCE_HASHES)
    for path, data in frozen_tcp_sources.items():
        assert module.SOURCE_HASHES[path] == module.hashlib.sha256(data).hexdigest()
        assert module.SOURCE_CRLF_HASHES[path] == module.hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()
        assert module.SOURCE_HASHES[path] != module.SOURCE_CRLF_HASHES[path]


@pytest.mark.parametrize("changed", [0, 1])
def test_source_guard_rejects_mixed_line_endings_without_normalizing(
    tmp_path, monkeypatch, frozen_tcp_sources, changed
):
    module = driver()
    monkeypatch.setattr(module, "verify_git", lambda _root, _head: None)
    for index, (path, data) in enumerate(frozen_tcp_sources.items()):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data.replace(b"\n", b"\r\n", 1) if index == changed else data)

    with pytest.raises(ValueError, match="Original TCP test source changed"):
        module.verify_source(tmp_path)
