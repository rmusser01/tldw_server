"""Pure observer controls: no sockets, application imports or child processes."""

import ast
import builtins
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ORIGINAL_SOURCE_SHA = "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"


def frozen_fixture_bytes(source_sha: str) -> bytes:
    """Read the diagnostic's application commit independently of this checkout."""
    import shutil

    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Read-only repaired source check requires Git")
    return subprocess.check_output(
        [git, "show", f"{source_sha}:tldw_Server_API/tests/Utils/test_quick_launch_scripts.py"],
        cwd=Path(__file__).resolve().parents[2],
        timeout=10,
    )


def driver():
    """Load only the separately owned diagnostic plugin."""
    path = Path(__file__).with_name("quicklaunch_macos_startup_diagnostic.py")
    assert path.is_file(), "The diagnostic plugin has not been implemented"
    spec = importlib.util.spec_from_file_location("quicklaunch_observer_controls", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def record(**changes):
    """Return one valid closed event."""
    return {
        "role": "api",
        "phase": "bootstrap",
        "elapsed_s": 0.1,
        "duration_s": None,
        "status": None,
        "errno": None,
        "error": None,
        **changes,
    }


@pytest.mark.parametrize(
    "change",
    (
        {"url": "PRIVATE"},
        {"phase": "PRIVATE"},
        {"error": "PRIVATE"},
        {"elapsed_s": float("nan")},
        {"status": True},
        {"errno": True},
        {"role": []},
        {"phase": []},
        {"error": []},
        {"duration_s": True},
        {"duration_s": float("inf")},
        {"duration_s": -0.01},
    ),
)
def test_metadata_refuses_unbounded_or_private_fields(change):
    """Unknown fields and noncanonical scalar values must never be published."""
    with pytest.raises(ValueError):
        driver().validate_record(record(**change))


def test_method_observer_preserves_arguments_result_and_error_identity():
    """Only fixed metadata surrounds the original operation."""
    module = driver()
    events, calls = [], []
    result = object()

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    wrapped = module.observe_call(events.append, "api", "bind_begin", "bind_end", original)
    assert wrapped("PRIVATE", flag=7) is result
    assert calls == [(("PRIVATE",), {"flag": 7})]
    failure = RuntimeError("PRIVATE")

    def fail():
        raise failure

    with pytest.raises(RuntimeError) as raised:
        module.observe_call(events.append, "api", "bind_begin", "bind_end", fail)()
    assert raised.value is failure
    assert "PRIVATE" not in json.dumps(events)


def test_import_observer_delegates_bind_dns_listen_and_probe_without_reading_body():
    """Exercise the real hook with fake standard-library classes, never a socket."""
    module = driver()
    events, calls = [], []

    class TCP:
        def server_bind(self):
            """Stand in for the actual kernel bind."""
            calls.append("bind")

    socket = SimpleNamespace(getfqdn=lambda host: calls.append("fqdn") or host)

    class HTTP(TCP):
        def server_bind(self):
            """Retain the standard library's original bind then reverse lookup."""
            super().server_bind()
            socket.getfqdn("PRIVATE")

        def server_activate(self):
            """Stand in for listen activation."""
            calls.append("listen")

    class Handler:
        def handle_one_request(self):
            """Stand in for one real request handler."""
            calls.append("request")

    http = SimpleNamespace(HTTPServer=HTTP, BaseHTTPRequestHandler=Handler)
    imports = []

    def original_import(*args):
        imports.append(args)
        return http

    hook = module.import_observer(
        original_import, {"socket": socket, "socketserver": SimpleNamespace(TCPServer=TCP)}, events.append, "api"
    )
    assert hook("http.server", None, None, ("HTTPServer",), 0) is http
    server = HTTP()
    server.server_bind()
    server.server_activate()
    Handler().handle_one_request()
    assert calls == ["bind", "fqdn", "listen", "request"]
    assert imports == [("http.server", None, None, ("HTTPServer",), 0)]
    assert "PRIVATE" not in json.dumps(events)

    class Opener:
        def open(self, url, timeout):
            """Return a response without exposing its body."""
            calls.append((url, timeout))
            return SimpleNamespace(status=200)

    request = SimpleNamespace(OpenerDirector=Opener)
    probe = module.import_observer(lambda *args: request, {}, events.append, "probe")
    probe("urllib.request", None, None, ("request",), 0)
    response = Opener().open("PRIVATE", timeout=2)
    assert response.status == 200
    assert calls[-1] == ("PRIVATE", 2)
    assert events[-1]["status"] == 200


def test_exec_observer_retains_exec_and_only_prefixes_the_exact_probe():
    """Do not remove the second Python startup or alter unrelated one-liners."""
    module = driver()
    calls = []
    failure = OSError("PRIVATE")

    def execute(path, argv):
        calls.append((path, argv))
        raise failure

    wrapped = module.exec_observer(execute, "PREFIX\n", "HEALTH", lambda event: None)
    for source in ("HEALTH", "OTHER"):
        with pytest.raises(OSError) as raised:
            wrapped("python", ["python", "-c", source, "PRIVATE"])
        assert raised.value is failure
    assert calls == [
        ("python", ["python", "-c", "PREFIX\nHEALTH", "PRIVATE"]),
        ("python", ["python", "-c", "OTHER", "PRIVATE"]),
    ]


def test_sink_marks_observer_failure_and_rejects_aliases(tmp_path):
    """An observer fault must invalidate the diagnostic without masking the caller."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    sink.emit(record())
    assert module.read_events(sink)[0]["phase"] == "bootstrap"
    sink.emit(record(url="PRIVATE"))
    with pytest.raises(ValueError):
        module.read_events(sink)


@pytest.mark.parametrize(
    "change",
    (
        {"event": "workflow_dispatch"},
        {"attempt": "2"},
        {"platform": "linux"},
        {"version": (3, 11)},
        {"ref": "refs/heads/dev"},
    ),
)
def test_admission_refuses_unowned_context(change):
    """Only the new first-push Mac cells may run the diagnostic."""
    values = {
        "event": "push",
        "attempt": "1",
        "platform": "darwin",
        "version": (3, 12),
        "ref": "refs/heads/codex/uat390-391-controlled-qualification-20261203",
        **change,
    }
    with pytest.raises(ValueError):
        driver().admit_context(**values)


def test_workflow_retains_frozen_case_and_original_budgets():
    """The diagnostic observes rather than replacing the original readiness verdict."""
    module = driver()
    root = Path(__file__).resolve().parents[2]
    path = root / ".github/workflows/quicklaunch-macos-startup-diagnostic.yml"
    assert path.is_file(), "The diagnostic workflow has not been implemented"
    workflow = yaml.safe_load(path.read_text())
    job = workflow["jobs"]["startup"]
    assert job["strategy"]["matrix"]["python"] == ["3.12", "3.13"]
    assert job["strategy"]["fail-fast"] is False
    assert job["steps"][0]["with"]["ref"] == module.SOURCE_SHA
    step = next(s for s in job["steps"] if s.get("name") == "Observe the original proxy-health case")
    assert module.NODEID in step["run"]
    assert "--reruns" not in step["run"]
    assert "timeout=300" in step["run"]
    assert "timeout_method=signal" in step["run"]


def test_repaired_candidate_pin_matches_the_published_fixture_and_guard():
    """Qualification must use the actual repaired commit, never relabel immutable 5ed."""
    module = driver()
    root = Path(__file__).resolve().parents[2]
    candidate = "3331d33256e26caf115e64661ddcbb6c5ac55af8"
    fixture = "tldw_Server_API/tests/Utils/test_quick_launch_scripts.py"
    body = frozen_fixture_bytes(candidate)
    tree = ast.parse(body)
    original = next(
        n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "FAKE_PYTHON_SOURCE" for t in n.targets)
    )
    assert candidate == module.SOURCE_SHA
    assert module.SOURCE_HASHES[fixture] == hashlib.sha256(body).hexdigest()
    assert hashlib.sha256(original.encode()).hexdigest() == module.FAKE_HASH
    workflow = yaml.safe_load((root / ".github/workflows/quicklaunch-macos-startup-diagnostic.yml").read_text())
    steps = workflow["jobs"]["startup"]["steps"]
    assert steps[0]["with"]["ref"] == candidate
    guard = next(step for step in steps if step.get("name") == "Frozen tracked source guard")
    assert f'test "$(git rev-parse HEAD)" = {candidate}' in guard["run"]
    assert "git diff --exit-code HEAD --" in guard["run"]


def test_portaudio_prerequisite_matches_frozen_mac_owners_before_python_dependencies():
    """Build PyAudio with the existing native recipe before installing Python deps."""
    module = driver()
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/quicklaunch-macos-startup-diagnostic.yml").read_text())
    steps = workflow["jobs"]["startup"]["steps"]
    native = [step for step in steps if step.get("uses") == "./.github/actions/setup-ffmpeg"]
    assert len(native) == 1, "The frozen PortAudio prerequisite is required"
    assert native[0]["with"] == {"install-ffmpeg": "false", "install-portaudio": "true"}
    dependencies = next(step for step in steps if step.get("name") == "Ordinary Python dependencies")
    assert steps.index(steps[0]) < steps.index(native[0]) < steps.index(dependencies)
    git = module.shutil.which("git")
    if git is None:
        raise RuntimeError("Read-only frozen source check requires Git")
    frozen = yaml.safe_load(
        subprocess.check_output(
            [git, "show", f"{ORIGINAL_SOURCE_SHA}:.github/workflows/ci.yml"], cwd=root, text=True, timeout=10
        )
    )
    for name in ("full-suite-macos-312-shards", "full-suite-os-313-release-shards"):
        owner = frozen["jobs"][name]["steps"]
        prerequisite = next(step for step in owner if step.get("uses") == native[0]["uses"])
        python = next(step for step in owner if step.get("uses") == dependencies["uses"])
        assert prerequisite["with"]["install-portaudio"] == "true" and owner.index(prerequisite) < owner.index(python)


def test_frozen_mac_owners_override_the_project_thread_default():
    """Both original hosted owners select signal despite the project default."""
    module = driver()
    root = Path(__file__).resolve().parents[2]
    git = module.shutil.which("git")
    if git is None:
        raise RuntimeError("Read-only frozen source check requires Git")
    frozen = yaml.safe_load(
        subprocess.check_output(
            [git, "show", f"{ORIGINAL_SOURCE_SHA}:.github/workflows/ci.yml"],
            cwd=root,
            text=True,
            timeout=10,
        )
    )
    owners = frozen["jobs"]
    mac312 = owners["full-suite-macos-312-shards"]
    mac313 = owners["full-suite-os-313-release-shards"]
    run312 = next(s["run"] for s in mac312["steps"] if s.get("name") == "Run OS shard tests")
    run313 = next(s["run"] for s in mac313["steps"] if s.get("name") == "Run release OS shard tests")
    assert "core-utils-tooling" in str(mac312["strategy"]["matrix"])
    assert "core-utils-tooling" in str(mac313["strategy"]["matrix"])
    assert "-o timeout_method=signal" in run312
    assert "-o timeout_method=${{ runner.os == 'Windows' && 'thread' || 'signal' }}" in run313


@pytest.mark.parametrize(
    ("ini_method", "cli_method", "cli_timeout", "env_timeout", "refused"),
    (
        ("signal", None, None, None, False),
        ("thread", None, None, None, True),
        ("signal", "thread", None, None, True),
        ("signal", None, 299, None, True),
        ("signal", None, None, "299", True),
    ),
)
def test_actual_configuration_refuses_timeout_profile_drift(
    tmp_path, monkeypatch, ini_method, cli_method, cli_timeout, env_timeout, refused
):
    """Effective CLI/environment overrides cannot change the original watchdog."""
    module = driver()
    report_dir = tmp_path / "private"
    monkeypatch.setenv("QL_DIAG_REPORT_DIR", str(report_dir))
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
        with pytest.raises(ValueError, match="Original case timeout profile changed"):
            module.pytest_configure(config)
        assert not report_dir.exists()
    else:
        module.pytest_configure(config)
        (event,) = module.read_events(module.STATE["sink"])
        assert {**event, "elapsed_s": 0.0} == module._event("parent", "diagnostic_only")


def test_probe_import_keeps_the_real_top_package_return_shape():
    """Plain import urllib.request returns urllib, not the request submodule."""
    module = driver()
    events = []

    class Opener:
        def open(self, url, timeout):
            """Return a fake response without network work."""
            return SimpleNamespace(status=200)

    request = SimpleNamespace(OpenerDirector=Opener)
    package = SimpleNamespace(request=request)
    hook = module.import_observer(lambda *args: package, {"urllib.request": request}, events.append, "probe")
    assert hook("urllib.request") is package
    assert Opener().open("PRIVATE", timeout=2).status == 200
    assert events[-1]["phase"] == "open_end"


def test_logging_fault_does_not_replace_the_original_operation(tmp_path):
    """Even two damaged observer leaves must not change the observed callable."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    outside = tmp_path / "outside"
    outside.write_bytes(b"PRIVATE")
    for leaf in (sink.events, sink.fault):
        Path(leaf).unlink()
        Path(leaf).symlink_to(outside)
    result = object()
    wrapped = module.observe_call(sink.emit, "api", "bind_begin", "bind_end", lambda: result)
    assert wrapped() is result
    assert outside.read_bytes() == b"PRIVATE"
    with pytest.raises(ValueError):
        module.read_events(sink)


def test_private_fifo_is_refused_before_open(tmp_path, monkeypatch):
    """A substituted pipe cannot block a diagnostic producer or reader."""
    module = driver()
    leaf = tmp_path / "fifo"
    os.mkfifo(leaf, 0o600)
    identity = (leaf.stat().st_dev, leaf.stat().st_ino)

    def forbidden(*args):
        raise AssertionError("FIFO must be refused before open")

    monkeypatch.setattr(module.os, "open", forbidden)
    with pytest.raises(ValueError):
        module._private_fd(str(leaf), identity, os.O_RDONLY)


def test_fixture_injection_retains_all_original_child_source(tmp_path):
    """Only the observer prefix may precede the exact frozen fixture program."""
    module = driver()
    tree = ast.parse(frozen_fixture_bytes(module.SOURCE_SHA))
    original = next(
        n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "FAKE_PYTHON_SOURCE" for t in n.targets)
    )
    sink = module.create_sink(tmp_path / "private")
    injected = module.inject_fixture_source(original, sink)
    assert injected.endswith(original)
    ast.parse(injected)
    with pytest.raises(ValueError):
        module.inject_fixture_source(original + "\n# changed", sink)


@pytest.mark.parametrize("version", ((3, 12), (3, 13)))
def test_both_declared_mac_cells_are_admitted(version):
    """The negative admission gate also has both positive counterparts."""
    driver().admit_context(
        event="push",
        attempt="1",
        platform="darwin",
        version=version,
        ref="refs/heads/codex/uat390-391-controlled-qualification-20261203",
    )


@pytest.mark.parametrize("exitstatus", (0, 2))
def test_observer_failure_never_masks_an_existing_pytest_failure(tmp_path, monkeypatch, exitstatus):
    """A diagnostic fault refuses success but preserves an original primary failure."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    sink.emit(record())
    sink.emit(record(url="PRIVATE"))
    module.STATE.update(sink=sink, root=tmp_path, injected=True)
    monkeypatch.setattr(module, "verify_source", lambda root: None)
    monkeypatch.setattr(module, "verify_observer", lambda: None)
    session = SimpleNamespace(exitstatus=exitstatus)
    module.pytest_sessionfinish(session, exitstatus)
    assert session.exitstatus == (exitstatus or 1)
    packet = json.loads(Path(sink.events).with_name("capsule.json").read_text())
    assert packet == [module._event("parent", "observer_error", status=1, error="observer")]


def test_event_count_cap_refuses_incomplete_evidence(tmp_path):
    """An overfull event window never becomes accepted timing evidence."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    for _ in range(module.MAX_EVENTS + 1):
        sink.emit(record())
    with pytest.raises(ValueError):
        module.read_events(sink)


def child_sandbox(tmp_path, argv, imports):
    """Provide fake import/exec/atexit boundaries while allowing only owned metadata IO."""
    callbacks, execs, errors = [], [], []
    fake_os = SimpleNamespace(**vars(os))
    fake_os.environ = {"FAKE_API_LOG": str(tmp_path / "api-log"), "PRIVATE": "NEVER-PUBLISH"}
    fake_os.execv = lambda path, args: execs.append((path, args))
    fake_sys = SimpleNamespace(
        argv=argv, executable="SYNTHETIC-PYTHON", modules={}, excepthook=lambda *args: errors.append(args)
    )
    modules = {
        "atexit": SimpleNamespace(register=lambda callback: callbacks.append(callback)),
        "builtins": SimpleNamespace(),
        "os": fake_os,
        "sys": fake_sys,
        **{name: __import__(name) for name in ("json", "math", "stat", "time")},
        **imports,
    }
    fake_sys.modules = modules

    def original_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name not in modules:
            raise AssertionError("Unexpected import in isolated child")
        return modules[name]

    modules["builtins"].__import__ = original_import
    namespace = {
        "__name__": "__main__",
        "__builtins__": {**vars(builtins), "__import__": lambda *args: modules["builtins"].__import__(*args)},
    }
    return namespace, fake_sys, callbacks, execs, errors


@pytest.mark.parametrize("failed", (False, True))
def test_actual_serialized_probe_preserves_proxy_timeout_exec_and_error_identity(tmp_path, failed):
    """Run the exact probe source through fake boundaries, never a child process or network."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    calls = []
    failure = ConnectionRefusedError(61, "NEVER-PUBLISH")

    class ProxyHandler:
        def __init__(self, proxies):
            """Keep the exact explicit empty proxy mapping."""
            calls.append(("proxies", proxies))

    class Opener:
        def open(self, url, timeout):
            """Provide only a response identity or the original error."""
            calls.append(("open", url, timeout))
            if failed:
                raise failure
            return SimpleNamespace(status=200)

    request = SimpleNamespace(ProxyHandler=ProxyHandler, OpenerDirector=Opener, build_opener=lambda handler: Opener())
    package = SimpleNamespace(request=request)
    imports = {"urllib.request": package}
    namespace, child_sys, callbacks, execs, errors = child_sandbox(
        tmp_path, ["fake.py", "-c", module.HEALTH_PROBE, "PRIVATE-URL"], imports
    )
    # The import return and sys.modules have the different shapes used by Python itself.
    child_sys.modules = {**child_sys.modules, "urllib.request": request}
    original = "import json, os, sys\nargs = sys.argv[1:]\nos.execv(sys.executable, [sys.executable, *args])\n"
    # Trusted checked-in observer and literal child source; imports/exec are in-process fakes.
    exec(compile(module.child_prefix(sink) + original, "synthetic-fake-python", "exec"), namespace)
    assert len(execs) == 1
    path, args = execs[0]
    assert path == "SYNTHETIC-PYTHON"
    assert args[:2] == [path, "-c"] and args[-1] == "PRIVATE-URL"
    assert args[2].endswith(module.HEALTH_PROBE)
    child_sys.argv = ["-c", "PRIVATE-URL"]
    if failed:
        with pytest.raises(ConnectionRefusedError) as raised:
            # Only the checked-in observer plus the exact fixed health snippet, under fake boundaries.
            exec(compile(args[2], "synthetic-probe", "exec"), namespace)
        assert raised.value is failure
        child_sys.excepthook(type(failure), failure, None)
        assert errors == [(type(failure), failure, None)]
    else:
        # The same trusted fixed snippet, with fake proxy/HTTP/exec implementations.
        exec(compile(args[2], "synthetic-probe", "exec"), namespace)
    for callback in callbacks:
        callback()
    assert calls == [("proxies", {}), ("open", "PRIVATE-URL", 2)]
    events = module.read_events(sink)
    assert events[-1]["phase"] == "probe_exit"
    assert events[-1]["status"] == int(failed)
    assert "PRIVATE" not in json.dumps(events)


def test_actual_serialized_api_keeps_repaired_bind_listen_and_real_fixture_200(tmp_path):
    """Execute the exact published repaired fixture against fake stdlib boundaries."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    calls = []

    class TCP:
        def server_bind(self):
            """Record a kernel-bind substitute without opening a socket."""
            calls.append("bind")
            self.server_address = self.address

    socket = SimpleNamespace(getfqdn=lambda host: calls.append("dns") or host)

    class Handler:
        def send_response(self, status):
            """Retain the actual generated handler's status."""
            calls.append(status)

        def end_headers(self):
            """No-op after recording the original response status."""

        def handle_one_request(self):
            """Invoke the actual generated Health.do_GET body."""
            self.do_GET()

    class HTTP(TCP):
        def __init__(self, address, handler):
            """Use the same bind/activate order as the real standard library."""
            self.address, self.handler = address, handler
            self.server_bind()
            self.server_activate()

        def server_bind(self):
            """Keep the original reverse-DNS operation after bind."""
            super().server_bind()
            socket.getfqdn(self.address[0])

        def server_activate(self):
            """Record listen without kernel IO."""
            calls.append("listen")

        def serve_forever(self):
            """Handle one original healthy request without blocking."""
            self.handler().handle_one_request()

    http = SimpleNamespace(BaseHTTPRequestHandler=Handler, HTTPServer=HTTP)
    imports = {"http.server": http, "socket": socket, "socketserver": SimpleNamespace(TCPServer=TCP)}
    namespace, _, _, _, _ = child_sandbox(tmp_path, ["fake.py", "-m", "uvicorn", "--port", "4242"], imports)
    tree = ast.parse(frozen_fixture_bytes(module.SOURCE_SHA))
    original = next(
        n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "FAKE_PYTHON_SOURCE" for t in n.targets)
    )
    # inject_fixture_source verifies the frozen child hash; fake stdlib classes create no sockets.
    exec(compile(module.inject_fixture_source(original, sink), "synthetic-api", "exec"), namespace)
    assert calls == ["bind", "listen", 200]
    events = module.read_events(sink)
    assert [event["phase"] for event in events] == [
        "bootstrap",
        "import_begin",
        "import_end",
        "socket_bind_begin",
        "socket_bind_end",
        "listen_begin",
        "listen_end",
        "request_begin",
        "request_end",
    ]
    assert "PRIVATE" not in json.dumps(events)


def test_partial_record_refuses_timing_evidence(tmp_path):
    """A process terminated while appending must not leave an accepted partial record."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    Path(sink.events).write_text(json.dumps(record()))
    with pytest.raises(ValueError):
        module.read_events(sink)


def test_import_observation_failure_does_not_replace_the_real_import():
    """An unavailable observation seam is a diagnostic fault, not an import substitution."""
    module = driver()
    events = []
    original = object()
    hook = module.import_observer(lambda *args: original, {}, events.append, "probe")
    assert hook("urllib.request") is original
    assert events[-1]["phase"] == "observer_error"


@pytest.mark.parametrize("exitstatus", (0, 2))
def test_capsule_write_failure_preserves_the_original_primary(tmp_path, monkeypatch, exitstatus):
    """Missing evidence refuses success without overwriting an existing failure code."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    sink.emit(record(role="parent", phase="test_teardown", status=exitstatus))
    module.STATE.update(sink=sink, root=tmp_path, injected=True)
    monkeypatch.setattr(module, "verify_source", lambda root: None)
    monkeypatch.setattr(module, "verify_observer", lambda: None)
    original_open = module.os.open

    def fail_capsule(path, *args):
        if str(path).endswith("capsule.json"):
            raise OSError("PRIVATE")
        return original_open(path, *args)

    monkeypatch.setattr(module.os, "open", fail_capsule)
    session = SimpleNamespace(exitstatus=exitstatus)
    module.pytest_sessionfinish(session, exitstatus)
    assert session.exitstatus == (exitstatus or 1)


def test_observer_checkout_must_match_the_published_diagnostic_head(monkeypatch):
    """Bind the sparse plugin to the actual workflow head without fetching anything."""
    module = driver()
    expected = "a" * 40
    monkeypatch.setenv("GITHUB_SHA", expected)
    calls = []

    def read_git(argv, **kwargs):
        calls.append((argv, kwargs))
        return expected + "\n" if "rev-parse" in argv else ""

    monkeypatch.setattr(module.subprocess, "check_output", read_git)
    module.verify_observer()
    assert len(calls) == 2
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: "b" * 40)
    with pytest.raises(ValueError):
        module.verify_observer()


def test_incomplete_observer_retains_valid_phase_facts(tmp_path, monkeypatch):
    """Missing child evidence is explicit while already-recorded facts remain available."""
    module = driver()
    sink = module.create_sink(tmp_path / "private")
    sink.emit(record(role="parent", phase="test_fail", status=1))
    sink.emit(record(role="parent", phase="test_teardown", status=0))
    module.STATE.update(sink=sink, root=tmp_path, injected=True)
    monkeypatch.setattr(module, "verify_source", lambda root: None)
    monkeypatch.setattr(module, "verify_observer", lambda: None)
    session = SimpleNamespace(exitstatus=1)
    module.pytest_sessionfinish(session, 1)
    packet = json.loads(Path(sink.events).with_name("capsule.json").read_text())
    assert [event["phase"] for event in packet] == ["test_fail", "test_teardown", "observer_error"]


@pytest.mark.parametrize("failed", (False, True))
def test_paired_duration_excludes_observer_io(tmp_path, monkeypatch, failed):
    """Slow metadata writes must not be reported as time inside the delegated call."""
    module = driver()
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    events = []
    failure = RuntimeError("PRIVATE")

    def emit(value):
        events.append(value)
        clock.now += 10

    def operation():
        clock.now += 0.25
        if failed:
            raise failure
        return "same-result"

    wrapped = module.observe_call(emit, "api", "fqdn_begin", "fqdn_end", operation)
    if failed:
        with pytest.raises(RuntimeError) as raised:
            wrapped()
        assert raised.value is failure
    else:
        assert wrapped() == "same-result"
    assert events[-1]["duration_s"] == 0.25
    assert clock.now == 20.25
