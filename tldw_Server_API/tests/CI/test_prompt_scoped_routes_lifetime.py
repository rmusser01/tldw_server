"""Pure actual-fixture lifetime controls; no HTTP, DB, thread or loop is started.

The fixed checked-in function bodies are trusted inputs, not an untrusted-code
sandbox. Owned inert seams replace constructors; installed modules are not faked.
A logical-local boundary proves owner selection, not native thread retirement.
"""

import ast
import inspect
import sqlite3
import threading
import unittest
from asyncio import CancelledError
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tldw_Server_API/tests/prompt_studio/test_prompt_expected_user.py"
CLOSE_SOURCE = ROOT / "tldw_Server_API/app/core/DB_Management/Prompts_DB.py"


def _actual_functions(namespace):
    fixture = next(
        node
        for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "scoped_routes"
    )
    fixture.decorator_list = []
    database = next(
        node
        for node in ast.parse(CLOSE_SOURCE.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "PromptsDatabase"
    )
    close = next(
        node for node in database.body if isinstance(node, ast.FunctionDef) and node.name == "close_connection"
    )
    for path, node in ((SOURCE, fixture), (CLOSE_SOURCE, close)):
        body = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        exec(compile(body, str(path), "exec"), namespace)


class _LogicalLocal:
    def __init__(self, owner, slots):
        self.owner = owner
        self.slots = slots

    @property
    def conn(self):
        return self.slots.get(self.owner.get())

    @conn.setter
    def conn(self, value):
        self.slots[self.owner.get()] = value


def _complete(awaitable):
    """Drive only immediate stdlib protocol operations, refusing any suspension."""
    iterator = awaitable.__await__()
    try:
        try:
            next(iterator)
        except StopIteration as finished:
            return finished.value
        raise AssertionError("unexpected asynchronous suspension")
    finally:
        iterator.close()


def _dependency(callback):
    if inspect.isasyncgenfunction(callback):
        return asynccontextmanager(callback)()

    @asynccontextmanager
    async def ordinary_value():
        yield callback()

    return ordinary_value()


@contextmanager
def _fixture():
    owner = ContextVar("owned_prompt_connection", default="fixture")
    main = Mock()
    slots = {"fixture": main}
    events = []
    database = SimpleNamespace(
        _local=_LogicalLocal(owner, slots), create_project=Mock(return_value={"id": 73}), create_prompt=Mock()
    )
    library = Mock()
    library.close_connection.side_effect = lambda: events.append("library-close")
    app = SimpleNamespace(include_router=Mock(), dependency_overrides={})
    client = SimpleNamespace(app=app)

    @contextmanager
    def client_factory(owned_app):
        client.app = owned_app
        events.append("client-enter")
        try:
            yield client
        finally:
            events.append("client-exit")

    deps = SimpleNamespace(get_prompt_studio_user=object(), get_prompt_studio_db=object(), get_security_config=object())
    namespace = {
        "PromptsDatabase": Mock(return_value=library),
        "AuthPrincipal": SimpleNamespace,
        "auth_deps": SimpleNamespace(get_auth_principal=object()),
        "FastAPI": lambda: app,
        "TestClient": client_factory,
        "prompt_studio_projects": SimpleNamespace(router=object()),
        "prompt_studio_prompts": SimpleNamespace(router=object()),
        "prompts": SimpleNamespace(router=object(), verify_prompts_user=object()),
        "prompt_studio_deps": deps,
        "get_prompts_db_for_user": object(),
        "SecurityConfig": SimpleNamespace,
        "sqlite3": sqlite3,
        "threading": threading,
        "logging": Mock(),
    }
    _actual_functions(namespace)
    database.close_connection = MethodType(namespace["close_connection"], database)
    fixture = namespace["scoped_routes"](database, Path("owned-unused"), SimpleNamespace(setattr=setattr))
    yielded = next(fixture)
    state = SimpleNamespace(
        owner=owner,
        main=main,
        slots=slots,
        database=database,
        library=library,
        app=app,
        events=events,
        callback=app.dependency_overrides[deps.get_prompt_studio_db],
        yielded=yielded,
        user=app.dependency_overrides[deps.get_prompt_studio_user],
    )
    try:
        yield state
    finally:
        try:
            next(fixture)
        except StopIteration:
            pass
        else:
            raise AssertionError("fixture unexpectedly yielded twice")


class PromptScopedRoutesLifetimeTests(unittest.TestCase):
    def request(self, state, failure=None):
        handle = Mock()
        observed = SimpleNamespace(closed=False, yielded=None)

        def mark_closed():
            observed.closed = True

        handle.close.side_effect = mark_closed

        async def body():
            async with _dependency(state.callback) as database:
                observed.yielded = database
                database._local.conn = handle
                if failure is not None:
                    raise failure

        return handle, observed, body()

    def test_success_releases_request_before_outer_fixture_cleanup(self):
        with _fixture() as state:
            token = state.owner.set("request")
            try:
                handle, observed, request = self.request(state)
                _complete(request)
                self.assertTrue(observed.closed)
                self.assertIs(observed.yielded, state.database)
                handle.close.assert_called_once_with()
                self.assertIsNone(state.slots["request"])
                state.main.close.assert_not_called()
                state.library.close_connection.assert_not_called()
            finally:
                state.owner.reset(token)
        self.assertEqual(state.events, ["client-enter", "client-exit", "library-close"])
        state.library.close_connection.assert_called_once_with()

    def test_request_errors_and_cancellation_keep_identity_and_close(self):
        for failure in (RuntimeError("owned request failure"), CancelledError("owned cancellation")):
            with self.subTest(exception=type(failure).__name__), _fixture() as state:
                token = state.owner.set("request")
                try:
                    handle, observed, request = self.request(state, failure)
                    with self.assertRaises(type(failure)) as caught:
                        _complete(request)
                    self.assertIs(caught.exception, failure)
                    self.assertTrue(observed.closed)
                    handle.close.assert_called_once_with()
                    state.main.close.assert_not_called()
                finally:
                    state.owner.reset(token)

    def test_dependency_keeps_handle_open_until_exit(self):
        with _fixture() as state:
            token = state.owner.set("request")
            try:
                handle = Mock()
                state.slots["request"] = handle
                manager = _dependency(state.callback)
                self.assertIs(_complete(manager.__aenter__()), state.database)
                handle.close.assert_not_called()
                self.assertFalse(_complete(manager.__aexit__(None, None, None)))
                handle.close.assert_called_once_with()
                state.main.close.assert_not_called()
            finally:
                state.owner.reset(token)

    def test_interleaved_owners_close_only_their_own_slot(self):
        with _fixture() as state:
            managers = {}
            handles = {name: Mock() for name in ("first", "second")}
            for name, handle in handles.items():
                token = state.owner.set(name)
                try:
                    state.slots[name] = handle
                    managers[name] = _dependency(state.callback)
                    self.assertIs(_complete(managers[name].__aenter__()), state.database)
                finally:
                    state.owner.reset(token)
            for name in ("second", "first"):
                token = state.owner.set(name)
                try:
                    self.assertFalse(_complete(managers[name].__aexit__(None, None, None)))
                    handles[name].close.assert_called_once_with()
                    if name == "second":
                        handles["first"].close.assert_not_called()
                    state.main.close.assert_not_called()
                finally:
                    state.owner.reset(token)

    def test_unexpected_close_fault_escapes_with_original_identity(self):
        with _fixture() as state:
            token = state.owner.set("request")
            try:
                fault = RuntimeError("owned close failure")
                handle = Mock()
                handle.close.side_effect = fault
                state.slots["request"] = handle
                manager = _dependency(state.callback)
                _complete(manager.__aenter__())
                with self.assertRaises(RuntimeError) as caught:
                    _complete(manager.__aexit__(None, None, None))
                self.assertIs(caught.exception, fault)
                handle.close.assert_called_once_with()
                self.assertIsNone(state.slots["request"])
                state.main.close.assert_not_called()
            finally:
                state.owner.reset(token)

    def test_original_fixture_identifiers_and_other_overrides_are_retained(self):
        with _fixture() as state:
            self.assertEqual(state.user(), {"user_id": "3", "client_id": "scope-test", "is_admin": False})
            self.assertEqual(state.yielded[1:], (state.database, state.library, 73))
            state.database.create_project.assert_called_once_with(name="Bob project", user_id="3")
            state.database.create_prompt.assert_called_once_with(
                project_id=73, name="Bob private", user_prompt="BOB CONTENT", client_id="scope-test"
            )
