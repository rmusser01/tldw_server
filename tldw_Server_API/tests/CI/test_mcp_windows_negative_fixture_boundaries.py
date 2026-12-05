"""Pure MCP fixture/error-mapping proof, not HTTPX runtime qualification.

Only fixed repository definitions and installed pure HTTPX exception classes
execute. Receiver/socket endpoints are explicitly inert; installed modules are
never fabricated. Trusted source uses ordinary builtins, not a sandbox.
"""

import ast
import builtins
import copy
import importlib.metadata
import inspect
import json
import ssl
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
TRANSPORT_TEST = ROOT / "tldw_Server_API/app/core/MCP_unified/tests/test_http_external_transport.py"
FACTORY_TEST = ROOT / "tldw_Server_API/app/core/MCP_unified/tests/test_model_completion_factory.py"
TRANSPORT = ROOT / "apps/mcp-unified/src/mcp_unified/federation/http_transport.py"
CONNECTION_CASE = "test_connect_failure_maps_reason_code"
JSON_CASE = "test_bad_operator_json_is_unavailable_without_leak"
IDS = ("empty", "empty-object", "array", "null", "duplicate-key", "over-limit")
_attempts = []
_guard_active = False


class ForbiddenRuntime(BaseException):
    """Keep accidental runtime/import dispatch fatal to this pure profile."""


def _refuse_runtime(event, _arguments):
    if _guard_active and event in {
        "subprocess.Popen",
        "socket.__new__",
        "socket.connect",
        "socket.bind",
        "sqlite3.connect",
        "ctypes.dlopen",
        "os.system",
        "os.fork",
        "os.posix_spawn",
    }:
        _attempts.append(event)
        raise ForbiddenRuntime("runtime start refused")


def _compile(nodes, path, namespace):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    body = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(body, str(path), "exec"), namespace)


def _boundary():
    """Project the exact pure exception hierarchy without importing HTTPX."""
    path = Path(importlib.metadata.distribution("httpx").locate_file("httpx/_exceptions.py"))
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    if not classes or any(isinstance(n, (ast.Import, ast.ImportFrom)) for node in classes for n in ast.walk(node)):
        raise AssertionError("pure HTTPX exception boundary changed")
    namespace = {"__name__": "owned_httpx_exception_projection"}
    _compile(classes, path, namespace)

    return SimpleNamespace(
        HTTPError=namespace["HTTPError"],
        ConnectError=namespace["ConnectError"],
        ConnectTimeout=namespace["ConnectTimeout"],
        ReadTimeout=namespace["ReadTimeout"],
        TimeoutException=namespace["TimeoutException"],
    )


def _mapping(boundary, immediate_wait):
    tree = ast.parse(TRANSPORT.read_text(encoding="utf-8"))
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "_reason_code_for_transport_error")
        or (isinstance(n, ast.ClassDef) and n.name == "HttpExternalTransportError")
    ]
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_HttpExternalTransportBase")
    owner.body = [
        n
        for n in owner.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"_error", "_transport_error", "_take_request_id", "_encode_payload"}
    ]
    streamable = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StreamableHttpExternalTransport"
    )
    streamable.body = [
        n
        for n in streamable.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in {"_request", "_require_client"}
    ]
    if len(nodes) != 2 or len(owner.body) != 4 or len(streamable.body) != 2:
        raise AssertionError("fixed error mapper boundary changed")
    namespace = {
        "httpx": boundary,
        "ssl": ssl,
        "deepcopy": copy.deepcopy,
        "json": json,
        "asyncio": SimpleNamespace(TimeoutError=TimeoutError, wait_for=immediate_wait),
    }
    _compile([*nodes, owner, streamable], TRANSPORT, namespace)
    return namespace


def _connection_case(namespace, inverse=None):
    tree = ast.parse(TRANSPORT_TEST.read_text(encoding="utf-8"))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TestStreamableHttpTransport")
    case = next(n for n in owner.body if isinstance(n, ast.AsyncFunctionDef) and n.name == CONNECTION_CASE)
    case.decorator_list = []
    imports = [n for n in ast.walk(case) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if imports:
        if (
            len(imports) != 1
            or not isinstance(imports[0], ast.Import)
            or [(n.name, n.asname) for n in imports[0].names] != [("socket", None)]
        ):
            raise AssertionError("unexpected connection fixture import")
        case.body.remove(imports[0])
    injections = [
        n
        for n in ast.walk(case)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "setattr"
    ]
    if injections and (
        len(injections) != 1
        or len(injections[0].args) != 3
        or not isinstance(injections[0].args[0], ast.Name)
        or injections[0].args[0].id != "transport"
        or not isinstance(injections[0].args[1], ast.Constant)
        or injections[0].args[1].value != "_send_request"
    ):
        raise AssertionError("only the owned MCP instance dispatch may be replaced")
    if inverse not in {None, "wrong_error", "missing_injection", "missing_close"}:
        raise AssertionError("unknown connection inverse")
    changed = 0
    for node in ast.walk(case):
        if (
            inverse == "wrong_error"
            and isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "httpx"
            and node.attr == "ConnectError"
        ):
            node.attr = "ReadTimeout"
            changed += 1
        if inverse in {"missing_injection", "missing_close"}:
            for _, value in ast.iter_fields(node):
                if isinstance(value, list):
                    for index, child in enumerate(value):
                        if (
                            inverse == "missing_injection"
                            and isinstance(child, ast.Expr)
                            and isinstance(child.value, ast.Call)
                            and isinstance(child.value.func, ast.Attribute)
                            and child.value.func.attr == "setattr"
                        ):
                            value[index] = ast.Pass()
                            changed += 1
                        if (
                            inverse == "missing_close"
                            and isinstance(child, ast.Expr)
                            and isinstance(child.value, ast.Await)
                            and isinstance(child.value.value, ast.Call)
                            and isinstance(child.value.value.func, ast.Attribute)
                            and child.value.value.func.attr == "close"
                        ):
                            value[index] = ast.Pass()
                            changed += 1
    if inverse is not None and changed != 1:
        raise AssertionError("fixed connection inverse target changed")
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_http_server_definition")
    _compile([helper, case], TRANSPORT_TEST, namespace)
    return namespace[CONNECTION_CASE]


def _complete(awaitable):
    """Drive only the immediate owned callback; refuse every suspension."""
    iterator = awaitable.__await__()
    try:
        try:
            next(iterator)
        except StopIteration as done:
            return done.value
        raise AssertionError("unexpected asynchronous suspension")
    finally:
        iterator.close()


@contextmanager
def _case(inverse=None):
    import pytest

    boundary = _boundary()
    instances, errors, calls, budgets = [], [], [], []

    async def immediate_wait(awaitable, *, timeout):
        budgets.append(timeout)
        return await awaitable

    namespace = _mapping(boundary, immediate_wait)

    class Receiver(namespace["StreamableHttpExternalTransport"]):
        """Only an owned call/close endpoint; no client/session/DB success model."""

        def __init__(self, definition, **kwargs):
            self.server_id, self.options, self.close_count = definition.id, kwargs, 0
            self._client, self._next_request_id = object(), 1
            self._request_timeout_s = kwargs["request_timeout_s"]
            instances.append(self)

        async def connect(self):
            calls.append("connect")
            try:
                await self._request("initialize", {}, timeout_s=self.options["connect_timeout_s"])
            except namespace["HttpExternalTransportError"] as error:
                errors.append(error.__cause__)
                raise

        async def _send_request(self, *_args):
            raise boundary.ReadTimeout("fixed pure boundary timeout")

        async def close(self):
            self.close_count += 1
            self._client = None

    namespace.update(
        pytest=pytest,
        httpx=boundary,
        StreamableHttpExternalTransport=Receiver,
        ExternalServerDefinition=lambda **values: SimpleNamespace(**values),
        socket=SimpleNamespace(
            socket=lambda: SimpleNamespace(
                bind=lambda *_: None, getsockname=lambda: ("127.0.0.1", 43127), close=lambda: None
            )
        ),
    )
    case = _connection_case(namespace, inverse)
    try:
        with pytest.MonkeyPatch.context() as scoped:
            arguments = {"self": None, "monkeypatch": scoped}

            def invoke():
                return _complete(case(**{name: arguments[name] for name in inspect.signature(case).parameters}))

            yield SimpleNamespace(
                invoke=invoke,
                instances=instances,
                errors=errors,
                calls=calls,
                budgets=budgets,
                boundary=boundary,
                namespace=namespace,
            )
    finally:
        try:
            if any(
                getattr(instance._send_request, "__func__", None) is not Receiver._send_request
                for instance in instances
            ):
                raise AssertionError("owned MCP receiver method was not restored")
        finally:
            for instance in instances:
                if instance.close_count == 0:
                    _complete(instance.close())


def _json_cases():
    import pytest

    tree = ast.parse(FACTORY_TEST.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == JSON_CASE)
    namespace = {"pytest": pytest}
    _compile([node], FACTORY_TEST, namespace)
    marks = namespace[JSON_CASE].pytestmark
    if len(marks) != 1 or marks[0].name != "parametrize" or marks[0].args[0] != "text":
        raise AssertionError("fixed JSON parameter boundary changed")
    return marks[0].args[1], marks[0].kwargs.get("ids")


def _validate_ids(ids):
    if not isinstance(ids, (tuple, list)) or len(ids) != 6:
        raise AssertionError("six explicit IDs required")
    if any(type(label) is not str or not label.isascii() or not 1 <= len(label) <= 32 for label in ids):
        raise AssertionError("bounded content-free IDs required")
    if len(set(ids)) != 6 or tuple(ids) != IDS:
        raise AssertionError("unique closed JSON ID labels required")


class MCPWindowsNegativeFixtureTests(unittest.TestCase):
    def test_typed_connection_fixture_maps_and_closes_owned_receiver(self):
        with _case() as case:
            case.invoke()
            self.assertEqual(len(case.instances), 1)
            self.assertEqual(case.instances[0].close_count, 1)
            self.assertEqual(case.instances[0].options, {"connect_timeout_s": 2.0, "request_timeout_s": 2.0})
            self.assertIs(type(case.errors[0]), case.boundary.ConnectError)
            self.assertEqual(case.calls, ["connect"])
            self.assertEqual(case.budgets, [2.0])
            self.assertIsNone(case.instances[0]._client)

    def test_json_cases_have_bounded_explicit_ids(self):
        _values, ids = _json_cases()
        _validate_ids(ids)

    def test_all_six_original_json_values_remain_exact(self):
        values, _ids = _json_cases()
        self.assertEqual(values, ["", "{}", "[]", "null", '{"accounting":{},"accounting":{}}', "x" * 65537])

    def test_wrong_error_and_missing_injection_fail_without_leaking(self):
        for inverse in ("wrong_error", "missing_injection"):
            with self.subTest(inverse=inverse), _case(inverse) as case:
                with self.assertRaises(AssertionError):
                    case.invoke()
                self.assertIs(type(case.errors[0]), case.boundary.ReadTimeout)
                self.assertEqual(case.instances[0].close_count, 1)
                self.assertEqual(case.calls, ["connect"])
                self.assertEqual(case.budgets, [2.0])

    def test_missing_fixture_close_fails_the_lifetime_oracle_before_safety_cleanup(self):
        with _case("missing_close") as case:
            case.invoke()
            with self.assertRaises(AssertionError):
                self.assertEqual(case.instances[0].close_count, 1)
            self.assertEqual(case.instances[0].close_count, 0)

    def test_actual_mapper_still_distinguishes_timeout_and_connection_failure(self):
        with _case() as case:
            mapper = case.namespace["_reason_code_for_transport_error"]
            self.assertEqual(mapper(case.boundary.ReadTimeout("pure")), "request_timeout")
            self.assertEqual(mapper(case.boundary.ConnectError("pure")), "connect_failed")

    def test_missing_duplicate_unbounded_or_payload_ids_are_rejected(self):
        for ids in (None, ["same"] * 6, [*IDS[:-1], "x" * 65537], [*IDS[:-1], "private payload"]):
            with self.subTest(kind=type(ids).__name__), self.assertRaises(AssertionError):
                _validate_ids(ids)

    def test_zz_no_runtime_start_was_attempted(self):
        self.assertEqual(_attempts, [])


if __name__ == "__main__":
    original_import = builtins.__import__
    allowed = sys.stdlib_module_names | {
        "__main__",
        "pytest",
        "_pytest",
        "py",
        "pluggy",
        "packaging",
        "pygments",
        "iniconfig",
        "typing_extensions",
        "exceptiongroup",
    }

    def guarded_import(name, *args, **kwargs):
        level = kwargs.get("level", args[3] if len(args) > 3 else 0)
        package = args[0].get("__package__", "") if args and isinstance(args[0], dict) else ""
        if (package if level else name).partition(".")[0] not in allowed:
            _attempts.append(name)
            raise ForbiddenRuntime("application or SDK import refused")
        return original_import(name, *args, **kwargs)

    try:
        _guard_active = True
        builtins.__import__ = guarded_import
        sys.addaudithook(_refuse_runtime)
        program = unittest.main(verbosity=2, exit=False)
    finally:
        _guard_active = False
        builtins.__import__ = original_import
    print(
        json.dumps(
            {"runtimeGuardAttempts": len(_attempts), "importHookRestored": builtins.__import__ is original_import}
        )
    )
    raise SystemExit(0 if program.result.wasSuccessful() and not _attempts else 1)
