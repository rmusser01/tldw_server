"""Pure controls for the distinct fcab diagnostic; no loop or socket starts."""

import copy
import hashlib
import importlib.util
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def driver():
    path = Path(__file__).with_name("windows_strict_deadline_fcab_diagnostic.py")
    assert path.is_file(), "Distinct fcab deadline diagnostic is not implemented"
    spec = importlib.util.spec_from_file_location("fcab_deadline_control_driver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_distinct_profile_refuses_old_source_other_python_and_replay():
    module = driver()
    admitted = {
        "event": "push",
        "ref": "refs/heads/codex/uat390-391-controlled-qualification-20261203",
        "attempt": "1",
        "platform": "win32",
        "version": (3, 12),
    }
    module.admit_context(**admitted)
    for changed in (
        {"version": (3, 13)},
        {"event": "workflow_dispatch"},
        {"attempt": "2"},
        {"platform": "darwin"},
        {"ref": "refs/heads/dev"},
    ):
        with pytest.raises(ValueError):
            module.admit_context(**{**admitted, **changed})
    assert module.SOURCE_SHA == "fcab5ada443c03e904d366677ff4676461fe6624"


@pytest.mark.parametrize("fails", [False, True])
def test_factory_preserves_arguments_return_and_exact_failure(fails):
    module = driver()
    client = SimpleNamespace(is_closed=False)
    failure = RuntimeError("synthetic private constructor text")
    calls = []
    clock = iter([10.0, 10.151])
    observation = module.Observation(clock=lambda: next(clock))

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        if fails:
            raise failure
        return client

    token = object()
    wrapped = observation.factory(original)
    if fails:
        with pytest.raises(RuntimeError) as caught:
            wrapped(token, timeout=0.15)
        assert caught.value is failure
    else:
        assert wrapped(token, timeout=0.15) is client
    assert calls == [((token,), {"timeout": 0.15})]
    assert observation.facts["factory_entered"] == 1
    assert observation.facts["factory_returned"] == (0 if fails else 1)
    assert observation.facts["constructor_seconds"] == pytest.approx(0.151)
    assert observation.facts["constructor_exception"] == ("RuntimeError" if fails else "none")


def inline(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as done:
        return done.value
    finally:
        coroutine.close()
    raise AssertionError("Pure coroutine unexpectedly suspended")


def valid_packet(module):
    observation = module.Observation()
    observation.facts.update(
        factory_entered=1,
        factory_returned=1,
        constructor_seconds=0.02,
        snapshot_before_cleanup=True,
        received=True,
        payload_count=1,
        inference_closed=True,
        client_closed_flag=True,
        reader_eof=[True],
        writer_closing=[True],
    )
    return module.packet(
        observation, {"setup": "passed", "call": "passed", "teardown": "passed"}, "none", [True] * 4, "f" * 40
    )


@pytest.mark.parametrize("changed", ["phase", "guard", "snapshot", "received", "client"])
def test_nonfailed_capsule_requires_actual_observations(changed):
    module = driver()
    value = valid_packet(module)
    if changed == "phase":
        value["outcomes"]["call"] = "missing"
    elif changed == "guard":
        value["source_guards"][2] = False
    elif changed == "snapshot":
        value["facts"]["snapshot_before_cleanup"] = False
    elif changed == "received":
        value["facts"]["received"] = None
    else:
        value["facts"]["client_closed_flag"] = None
    with pytest.raises(ValueError):
        module.validate_packet(value)


@pytest.mark.parametrize("failure", [None, RuntimeError("synthetic private body"), KeyboardInterrupt()])
def test_upstream_snapshots_before_owned_cleanup_preserving_tuple_and_error(failure):
    module = driver()
    observation = module.Observation()
    client = SimpleNamespace(is_closed=False)
    observation.client = client
    state = {"received": True, "closed": False}
    reader = SimpleNamespace(at_eof=lambda: False)
    writer = SimpleNamespace(is_closing=lambda: False)
    observation.connections.append((reader, writer))
    value = (
        "PRIVATE",
        SimpleNamespace(is_set=lambda: state["received"]),
        SimpleNamespace(is_set=lambda: state["closed"]),
        [{}],
    )
    arguments, order = [], []

    @asynccontextmanager
    async def original(*args, **kwargs):
        arguments.append((args, kwargs))
        try:
            yield value
        finally:
            order.append("original_cleanup")
            state["closed"] = True
            client.is_closed = True

    async def use():
        async with observation.upstream(original)(17, hold=True) as returned:
            assert returned is value
            if failure is not None:
                raise failure

    if failure is None:
        inline(use())
    else:
        with pytest.raises(type(failure)) as caught:
            inline(use())
        assert caught.value is failure
    assert arguments == [((17,), {"hold": True})] and order == ["original_cleanup"]
    assert observation.facts["snapshot_before_cleanup"] is True
    assert observation.facts["inference_closed"] is observation.facts["client_closed_flag"] is False
    assert observation.facts["reader_eof"] == observation.facts["writer_closing"] == [False]
    assert state["closed"] is client.is_closed is True
    assert "PRIVATE" not in json.dumps(observation.facts)


@pytest.mark.parametrize("fails", [False, True])
def test_test_module_facade_forwards_real_objects_without_global_mutation(fails):
    module = driver()
    observation = module.Observation()
    reader, writer, server, marker = object(), object(), object(), object()
    failure = RuntimeError("synthetic private callback")
    calls = []

    async def callback(actual_reader, actual_writer):
        assert actual_reader is reader and actual_writer is writer
        if fails:
            raise failure
        return marker

    async def original(connected, *args, **kwargs):
        calls.append((args, kwargs))
        returned = await connected(reader, writer)
        assert returned is marker
        return server

    original_asyncio = SimpleNamespace(start_server=original, marker=marker)
    facade = observation.asyncio_facade(original_asyncio)
    if fails:
        with pytest.raises(RuntimeError) as caught:
            inline(facade.start_server(callback, "fixed", backlog=3))
        assert caught.value is failure
    else:
        assert inline(facade.start_server(callback, "fixed", backlog=3)) is server
    assert original_asyncio.start_server is original and facade.marker is marker
    assert calls == [(("fixed",), {"backlog": 3})] and observation.connections == [(reader, writer)]


def test_call_hook_restores_all_bindings_before_teardown_even_on_error():
    module = driver()
    observation = module.Observation()
    original_asyncio = SimpleNamespace(start_server=object())
    original_upstream, original_factory = object(), object()
    original_adapters = SimpleNamespace(_hc_create_async_client=original_factory)
    target = SimpleNamespace(asyncio=original_asyncio, upstream=original_upstream, local_adapters=original_adapters)
    module.STATE.update(observation=observation)
    hook = module.pytest_runtest_call(SimpleNamespace(module=target))
    next(hook)
    assert target.asyncio is not original_asyncio
    failure = RuntimeError("synthetic original call")
    with pytest.raises(RuntimeError) as caught:
        hook.throw(failure)
    assert caught.value is failure
    assert target.asyncio is original_asyncio and target.upstream is original_upstream
    assert target.local_adapters is original_adapters and original_adapters._hc_create_async_client is original_factory


@pytest.mark.parametrize("fault", ["clock", "snapshot"])
def test_observer_fault_latches_failure_without_changing_original_operation(fault):
    module = driver()

    def broken():
        raise RuntimeError("synthetic private observer text")

    observation = module.Observation(clock=broken if fault == "clock" else lambda: 0.0)
    client = SimpleNamespace(is_closed=False)
    assert observation.factory(lambda **kwargs: client)(timeout=0.15) is client
    if fault == "snapshot":
        observation.capture((None, SimpleNamespace(is_set=broken), None, []))
    assert observation.failed is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("constructor_seconds", float("nan")),
        ("constructor_seconds", -1),
        ("payload_count", True),
        ("factory_returned", 2),
        ("reader_eof", ["PRIVATE"]),
        ("received", "PRIVATE"),
        ("constructor_exception", "SyntheticPrivateName"),
    ],
)
def test_schema_rejects_sensitive_or_noncanonical_fact_values(field, value):
    module = driver()
    packet = valid_packet(module)
    packet["facts"][field] = value
    with pytest.raises(ValueError):
        module.validate_packet(packet)


def test_schema_preserves_real_failure_but_never_admits_native_acceptance():
    module = driver()
    value = valid_packet(module)
    value["outcomes"]["call"] = "failed"
    value["call_exception"] = "TimeoutError"
    value["facts"].update(received=False, payload_count=0, inference_closed=False)
    assert module.validate_packet(value) is value
    for changed in (
        {"native_acceptance": True},
        {"diagnostic_only": False},
        {"source_sha": "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"},
        {"body": "PRIVATE"},
    ):
        with pytest.raises(ValueError):
            module.validate_packet({**value, **changed})


def test_closed_exception_class_does_not_read_or_emit_exception_text():
    module = driver()

    class SyntheticPrivateError(Exception):
        def __str__(self):
            raise AssertionError("exception text accessed")

    assert module.exception_class(SyntheticPrivateError("PRIVATE")) == "other"
    assert module.exception_class(TimeoutError("PRIVATE")) == "TimeoutError"


@pytest.mark.parametrize("nodes", [[], ["wrong"], ["exact", "exact"]])
def test_collection_rejects_missing_wrong_and_duplicate_nodes(nodes):
    module = driver()
    module.STATE.update(observation=module.Observation())
    with pytest.raises(ValueError):
        module.pytest_collection_modifyitems(
            [SimpleNamespace(nodeid=module.NODE if node == "exact" else node) for node in nodes]
        )


def test_source_and_observer_guards_use_distinct_immutable_identities(tmp_path, monkeypatch):
    module = driver()
    calls = []
    monkeypatch.setattr(module, "verify_git", lambda root, expected: calls.append((root, expected)))
    path = tmp_path / module.SOURCE_PATH
    path.parent.mkdir(parents=True)
    data = b"fixed test source\n"
    path.write_bytes(data)
    monkeypatch.setattr(module, "SOURCE_HASHES", {hashlib.sha256(data).hexdigest()})
    module.verify_source(tmp_path)
    assert calls == [(tmp_path, module.SOURCE_SHA)]
    path.write_bytes(data + b"changed")
    with pytest.raises(ValueError):
        module.verify_source(tmp_path)
    monkeypatch.setenv("GITHUB_SHA", "f" * 40)
    module.verify_observer()
    assert calls[-1] == (Path(module.__file__).resolve().parents[2], "f" * 40)
    monkeypatch.setenv("GITHUB_SHA", "PRIVATE")
    with pytest.raises(ValueError):
        module.verify_observer()


@pytest.mark.parametrize("original_exit", [0, 1])
@pytest.mark.parametrize("fault", ["guard", "publish", "phase"])
def test_final_faults_revoke_success_without_masking_original_failure(tmp_path, monkeypatch, original_exit, fault):
    module = driver()
    observation = module.Observation()
    observation.facts.update(valid_packet(module)["facts"])
    outcomes = {"setup": "passed", "call": "passed", "teardown": "passed"}
    if fault == "phase":
        outcomes.pop("call")
    module.STATE.update(
        observation=observation,
        root=tmp_path,
        directory=tmp_path,
        observer="f" * 40,
        outcomes=outcomes,
        call_exception="none",
        source_guards=[True, True, False, False],
    )
    calls = []

    def guard(root=None):
        calls.append(root)
        if fault == "guard":
            raise ValueError("fixed guard refusal")

    monkeypatch.setattr(module, "verify_source", guard)
    monkeypatch.setattr(module, "verify_observer", guard)
    published = []

    def publish(directory, value):
        if fault == "publish":
            raise OSError("fixed sink refusal")
        published.append(copy.deepcopy(value))

    monkeypatch.setattr(module, "publish", publish)
    session = SimpleNamespace(exitstatus=original_exit)
    module.pytest_sessionfinish(session, original_exit)
    assert session.exitstatus == 1 and observation.failed is True
    assert calls == [tmp_path, None]
    if published:
        assert published[0]["observer_failed"] is True


def test_new_workflow_invokes_only_one_original_case_with_unchanged_budget_and_privacy():
    module = driver()
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/windows-strict-deadline-fcab-diagnostic.yml").read_text())
    assert set(workflow["jobs"]) == {"deadline"}
    job = workflow["jobs"]["deadline"]
    assert job["runs-on"] == "windows-latest" and job["timeout-minutes"] == 20 and "strategy" not in job
    assert job["steps"][0]["with"]["ref"] == module.SOURCE_SHA
    setup = next(step for step in job["steps"] if step.get("name") == "Ordinary Python dependencies")
    assert setup["with"] == {"python-version": "3.12", "extras": "dev", "use-uv": "true"}
    run = next(step["run"] for step in job["steps"] if step.get("name") == "Observe the unchanged deadline case once")
    assert run.count(module.NODE) == 1 and run.count("python -m pytest") == 1
    assert all(
        flag in run
        for flag in (
            "timeout=300",
            "timeout_method=thread",
            "--no-summary",
            "--tb=no",
            "--show-capture=no",
            "-p no:faulthandler",
        )
    )
    assert "--reruns" not in run and "OTEL_SDK_DISABLED" not in job["env"]
    assert "$captured = & python -m pytest" in run and "2>&1" in run
    assert "$captured = $null" in run and "exit $testExit" in run
    assert "Write-Output $captured" not in run
    artifact = job["steps"][-1]["with"]
    assert artifact["path"].endswith("/capsule.json") and artifact["if-no-files-found"] == "error"


@pytest.mark.parametrize(
    "method,timeout,refused", [("thread", 300, False), ("signal", 300, True), ("thread", 299, True)]
)
def test_configuration_keeps_effective_original_timeout_and_private_output(
    tmp_path, monkeypatch, method, timeout, refused
):
    module = driver()
    output = tmp_path / "metadata"
    monkeypatch.setenv("WINDOWS_STRICT_DEADLINE_REPORT_DIR", str(output))
    monkeypatch.setenv("GITHUB_SHA", "f" * 40)
    monkeypatch.setattr(module, "admit_context", lambda **kwargs: None)
    calls = []
    monkeypatch.setattr(module, "verify_source", lambda root: calls.append("source"))
    monkeypatch.setattr(module, "verify_observer", lambda: calls.append("observer"))
    options = {"timeout": timeout, "timeout_method": method}
    config = SimpleNamespace(getoption=options.__getitem__, getini=options.__getitem__)
    if refused:
        with pytest.raises(ValueError):
            module.pytest_configure(config)
        assert not output.exists() and calls == []
    else:
        module.pytest_configure(config)
        assert output.is_dir() and calls == ["source", "observer"]
        assert module.STATE["source_guards"] == [True, True, False, False]
        with pytest.raises(FileExistsError):
            module.pytest_configure(config)


def test_factory_cancellation_identity_and_cleanup_are_untouched():
    module = driver()
    observation = module.Observation(clock=lambda: 0.0)
    failure = KeyboardInterrupt()
    closed = []

    def original(*args, **kwargs):
        try:
            raise failure
        finally:
            closed.append("original_only")

    with pytest.raises(KeyboardInterrupt) as caught:
        observation.factory(original)(timeout=0.15)
    assert caught.value is failure and closed == ["original_only"]
    assert observation.facts["constructor_exception"] == "other"


def test_duplicate_pytest_phase_revokes_observer_success():
    module = driver()
    observation = module.Observation()
    module.STATE.update(observation=observation, outcomes={"call": "passed"})
    report = SimpleNamespace(when="call", outcome="passed")
    hook = module.pytest_runtest_makereport(SimpleNamespace(), SimpleNamespace(excinfo=None))
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(SimpleNamespace(get_result=lambda: report))
    assert observation.failed is True


def test_observer_identity_cannot_change_between_the_two_guards(tmp_path, monkeypatch):
    module = driver()
    monkeypatch.setenv("GITHUB_SHA", "e" * 40)
    module.STATE.update(observer="f" * 40)
    calls = []
    monkeypatch.setattr(module, "verify_git", lambda *args: calls.append(args))
    with pytest.raises(ValueError):
        module.verify_observer()
    assert module.STATE["observer"] != module.observer_sha()
    assert calls == []
