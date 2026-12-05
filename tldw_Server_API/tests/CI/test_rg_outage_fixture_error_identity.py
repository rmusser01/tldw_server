"""Closed actual-source outage controls; no Redis, socket or event loop starts.

Fixed checked-in bodies and installed public dependency source are trusted code,
not an untrusted-code sandbox. Constructor and upper-reserve graph seams are
explicit owned values; no installed application/SDK module is fabricated. Redis
exception and command bodies execute without importing that SDK. The original
warning body uses real synchronous Loguru sinks and its original cleanup.
"""

from __future__ import annotations

import ast
import json
import math
from enum import Enum
from importlib.metadata import distribution
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest
from loguru import logger

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tldw_Server_API/tests/Resource_Governance/test_rg_fail_modes_across_categories.py"
GOVERNOR = ROOT / "tldw_Server_API/app/core/Resource_Governance/governor_redis.py"
POLICY = ROOT / "tldw_Server_API/app/core/Resource_Governance/policy_eval.py"
WARNING_CASE = "test_a_redis_outage_is_logged_as_a_warning_once_a_minute"


def _node(path: Path, name: str, parent: str | None = None):
    nodes = ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body
    if parent:
        nodes = next(node.body for node in nodes if isinstance(node, ast.ClassDef) and node.name == parent)
    matches = [
        node
        for node in nodes
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
        and not node.decorator_list
    ]
    assert len(matches) == 1
    return matches[0]


def _execute(nodes: list, path: Path, namespace: dict) -> None:
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    body = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(body, str(path), "exec"), namespace)


def _complete(awaitable):
    """Drive immediate coroutine calls, refusing any asynchronous suspension."""
    iterator = awaitable.__await__()
    try:
        try:
            next(iterator)
        except StopIteration as finished:
            return finished.value
        raise AssertionError("unexpected asynchronous suspension")
    finally:
        iterator.close()


def _case(*, timeout_identity: bool = False, interval: float | None = None, suppress: bool = False):
    redis = distribution("redis")
    errors = Path(redis.locate_file("redis/exceptions.py"))
    commands = Path(redis.locate_file("redis/commands/core.py"))
    namespace = {"__name__": "_owned_rg_fixture", "Enum": Enum, "json": json, "math": math}
    error_nodes = ast.parse(errors.read_text(encoding="utf-8")).body
    error_names = {"ExceptionType", "RedisError", "ConnectionError", "TimeoutError"}
    selected = [node for node in error_nodes if isinstance(node, ast.ClassDef) and node.name in error_names]
    assert {node.name for node in selected} >= {"RedisError", "ConnectionError", "TimeoutError"}
    assert not any(node.decorator_list for node in selected)
    _execute(selected, errors, namespace)
    connection_error = namespace.pop("ConnectionError")
    timeout_error = namespace.pop("TimeoutError")
    namespace.update(RedisConnectionError=timeout_error if timeout_identity else connection_error)

    transport_calls = []

    async def original_transport(*args, **kwargs):
        transport_calls.append((args, kwargs))
        raise timeout_error("owned transport timeout")

    client = SimpleNamespace(execute_command=original_transport)
    for name, parent in (
        ("zcard", "SortedSetCommands"),
        ("zremrangebyscore", "SortedSetCommands"),
        ("script_load", "ScriptCommands"),
    ):
        _execute([_node(commands, name, parent)], commands, namespace)
        setattr(client, name, MethodType(namespace[name], client))
    constructor = Mock(return_value=client)
    retry = Mock(return_value=sentinel.retry)
    backoff = Mock(return_value=sentinel.backoff)
    namespace.update(aioredis=SimpleNamespace(Redis=constructor), Retry=retry, NoBackoff=backoff)
    _execute([_node(SOURCE, "_redis_down_client")], SOURCE, namespace)
    clock = [1000.0]
    policy = SimpleNamespace(
        logger=logger,
        math=math,
        time=SimpleNamespace(monotonic=lambda: clock[0]),
    )
    policy_globals = [
        node
        for node in ast.parse(POLICY.read_text(encoding="utf-8")).body
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_REDIS_WARNING_INTERVAL_SEC" for target in node.targets
            )
        )
        or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_last_redis_warning"
        )
    ]
    assert len(policy_globals) == 2
    _execute([*policy_globals, _node(POLICY, "log_redis_failure")], POLICY, policy.__dict__)
    assert policy.log_redis_failure.__globals__ is policy.__dict__
    if interval is not None:
        policy._REDIS_WARNING_INTERVAL_SEC = interval
    namespace.update(_REDIS_ERRORS=(namespace["RedisError"],), log_redis_failure=policy.log_redis_failure)
    catches = next(
        node
        for node in ast.parse(GOVERNOR.read_text(encoding="utf-8")).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_RG_NONCRITICAL_EXCEPTIONS"
    )
    _execute([catches], GOVERNOR, namespace)
    methods = [
        _node(GOVERNOR, name, "RedisResourceGovernor")
        for name in ("_client_get", "_purge_and_count", "_allow_requests_sliding_check_only")
    ]
    _execute([_node(GOVERNOR, "_FallbackToMemory"), *methods], GOVERNOR, namespace)
    governors = []

    def governor(config, ns):
        if suppress:
            policy._last_redis_warning[ns] = clock[0]
        owned = SimpleNamespace(_client=None, _keys=SimpleNamespace(ns=ns))
        for method in methods:
            setattr(owned, method.name, MethodType(namespace[method.name], owned))

        async def reserve(request):
            # Upper reserve graph is an explicit seam, not a governor integration
            # claim. Its real purge/check/error/log path consumes the fixture.
            return await owned._allow_requests_sliding_check_only(
                key=f"{ns}:owned",
                limit=config["requests"]["rpm"],
                window=60,
                units=request.categories["requests"]["units"],
                now=clock[0],
                fail_mode=config["fail_mode"],
            )

        owned.reserve = reserve
        governors.append(owned)
        return owned

    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    original = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == WARNING_CASE)
    assert [ast.unparse(node) for node in original.decorator_list] == ["pytest.mark.asyncio"]
    original.decorator_list = []
    imports = [
        node
        for node in original.body
        if isinstance(node, ast.ImportFrom) and node.module == "tldw_Server_API.app.core.Resource_Governance"
    ]
    assert (
        len(imports) == 1
        and ast.unparse(imports[0]) == "from tldw_Server_API.app.core.Resource_Governance import policy_eval"
    )
    original.body.remove(imports[0])  # the one exact app import is an explicit source projection
    namespace.update(policy_eval=policy, _governor=governor, RGRequest=SimpleNamespace)
    _execute([original], SOURCE, namespace)
    return SimpleNamespace(
        namespace=namespace,
        body=namespace[WARNING_CASE],
        make_client=namespace["_redis_down_client"],
        client=client,
        connection_error=connection_error,
        timeout_error=timeout_error,
        constructor=constructor,
        retry=retry,
        backoff=backoff,
        policy=policy,
        clock=clock,
        governors=governors,
        transport_calls=transport_calls,
    )


def _run_warning(case):
    with pytest.MonkeyPatch.context() as monkeypatch:
        _complete(case.body(monkeypatch))


def _warning_fails(case):
    with pytest.raises(AssertionError) as failure:
        _run_warning(case)
    traceback = failure.value.__traceback__
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    assert traceback.tb_frame.f_code is case.body.__code__


def test_actual_warning_body_consumes_the_promised_connection_error():
    case = _case()
    _run_warning(case)
    assert len(case.governors) == 1
    assert not case.transport_calls


@pytest.mark.parametrize(
    "method,args",
    [
        ("execute_command", ("PING",)),
        ("zcard", ("owned",)),
        ("zremrangebyscore", ("owned", 0, 1)),
        ("script_load", ("return 1",)),
    ],
)
def test_actual_fixture_keeps_receiver_options_and_typed_command_failure(method, args):
    case = _case()
    client = case.make_client()
    assert client is case.client
    case.constructor.assert_called_once_with(
        host="127.0.0.1", port=1, socket_connect_timeout=0.2, retry=sentinel.retry, decode_responses=True
    )
    case.retry.assert_called_once_with(sentinel.backoff, 0)
    case.backoff.assert_called_once_with()
    with pytest.raises(case.connection_error) as failure:
        _complete(getattr(client, method)(*args))
    assert type(failure.value) is case.connection_error
    assert not case.transport_calls


def test_original_warning_assertion_rejects_timeout_identity():
    _warning_fails(_case(timeout_identity=True))


def test_original_warning_assertion_rejects_duplicate_emission():
    _warning_fails(_case(interval=0.0))


def test_original_warning_assertion_rejects_missing_emission():
    _warning_fails(_case(suppress=True))


def test_actual_warning_cadence_boundary_namespace_and_exception_privacy():
    case = _case()
    seen = []
    sink = logger.add(lambda message: seen.append(message.record["message"]), level="WARNING", enqueue=False)
    try:
        error = case.connection_error("owned private error detail")
        case.policy.log_redis_failure("owned-a", error)
        case.clock[0] = 1059.999
        case.policy.log_redis_failure("owned-a", error)
        assert len(seen) == 1
        case.clock[0] = 1060.0
        case.policy.log_redis_failure("owned-a", error)
        case.policy.log_redis_failure("owned-b", error)
    finally:
        logger.remove(sink)
    assert len(seen) == 3
    assert all("owned private error detail" not in message for message in seen)
