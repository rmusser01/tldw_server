"""Pure actual-fixture ownership controls; no app, HTTP, DB or OS runtime.

Fixed checked-in named source is trusted code, not an untrusted-code sandbox.
Only app import/reload, client, constructor and path lifecycle seams are inert;
no installed module or database-result behavior is fabricated.
"""

import ast
import builtins
import inspect
import json
import sys
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tldw_Server_API/tests/Collections/test_reading_digests.py"
SCHEDULER = ROOT / "tldw_Server_API/app/services/reading_digest_scheduler.py"
_ABSENT = object()
_attempts = []
_guard_active = False


class ForbiddenRuntime(BaseException):
    """Keep accidental application/runtime dispatch fatal to these controls."""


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


class _Inverse(ast.NodeTransformer):
    """Only the four fixed ownership counterexamples below are accepted."""

    def __init__(self, name):
        if name not in {None, "reuse_root", "retain_scheduler", "omit_close", "foreign_close"}:
            raise AssertionError("unknown ownership inverse")
        self.name, self.changed = name, 0

    def visit_Assign(self, node):
        if self.name == "reuse_root" and any(isinstance(t, ast.Name) and t.id == "base_dir" for t in node.targets):
            node.value = ast.parse('Path.cwd() / "Databases" / "test_reading_digest"', mode="eval").body
            self.changed += 1
        return self.generic_visit(node)

    def visit_Expr(self, node):
        call = node.value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            if (
                self.name == "retain_scheduler"
                and call.func.attr == "setattr"
                and len(call.args) >= 2
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == "reading_digest_scheduler"
                and isinstance(call.args[1], ast.Constant)
                and call.args[1].value == "_INSTANCE"
            ):
                self.changed += 1
                return ast.Pass()
            if (
                self.name in {"omit_close", "foreign_close"}
                and call.func.attr == "close_all"
                and isinstance(call.func.value, ast.Call)
                and isinstance(call.func.value.func, ast.Attribute)
                and isinstance(call.func.value.func.value, ast.Name)
                and call.func.value.func.value.id == "backend"
            ):
                self.changed += 1
                if self.name == "omit_close":
                    return ast.Pass()
                call.func.value.func.value = ast.Name(id="foreign_backend", ctx=ast.Load())
        return self.generic_visit(node)


def _actual_function(path, name, namespace, inverse=None):
    node = next(
        n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    imports = [n for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if name == "client_with_user":
        if (
            len(imports) != 1
            or not isinstance(imports[0], ast.ImportFrom)
            or imports[0].module != "tldw_Server_API.app"
            or [(n.name, n.asname) for n in imports[0].names] != [("main", "app_main")]
        ):
            raise AssertionError("unexpected fixture import boundary")
        for parent in ast.walk(node):
            for _, value in ast.iter_fields(parent):
                if isinstance(value, list) and imports[0] in value:
                    value.remove(imports[0])
        mutation = _Inverse(inverse)
        node = mutation.visit(node)
        if inverse is not None and mutation.changed != 1:
            raise AssertionError("ownership inverse target changed")
    elif imports or inverse is not None:
        raise AssertionError("unexpected scheduler boundary")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    body = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    exec(compile(body, str(path), "exec"), namespace)
    return namespace[name]


class _Path:
    """Path-selection observations only; mkdir/remove never touch a filesystem."""

    def __init__(self, world, value):
        self.world, self.value = world, value

    def __truediv__(self, part):
        return _Path(self.world, self.value + "/" + str(part))

    def __str__(self):
        return self.value

    def mkdir(self, **_kwargs):
        self.world.directories.add(self.value)


class _Scope:
    def __init__(self, environment):
        self.environment, self.stack = environment, ExitStack()

    def setenv(self, name, value):
        self.stack.enter_context(patch.dict(self.environment, {name: value}))

    def setattr(self, target, name, value, raising=True):
        self.stack.enter_context(patch.object(target, name, value, create=not raising))

    @contextmanager
    def context(self):
        child = _Scope(self.environment)
        try:
            yield child
        finally:
            child.stack.close()


class _World:
    def __init__(self, setting="prior-settings"):
        self.environment = {
            "USER_DB_BASE_DIR": "prior-env",
            "JOBS_DB_PATH": "prior-jobs",
            "ROUTES_ENABLE": "prior-routes",
        }
        self.initial_environment = dict(self.environment)
        self.settings = SimpleNamespace()
        self.settings.get = lambda key: getattr(self.settings, key, None)
        if setting is not _ABSENT:
            self.settings.USER_DB_BASE_DIR = setting
        self.setting = setting
        self.directories, self.markers = set(), set()
        self.foreign_pool = SimpleNamespace(close_all=Mock())
        self.foreign_backend = SimpleNamespace(get_pool=lambda: self.foreign_pool)
        self.foreign_scheduler = object()
        self.scheduler = SimpleNamespace(_INSTANCE=self.foreign_scheduler)
        self.scheduler._ReadingDigestScheduler = lambda: self.active.scheduler
        _actual_function(SCHEDULER, "get_reading_digest_scheduler", self.scheduler.__dict__)

        class Facades:
            pass

        Facades.for_user = classmethod(
            lambda cls, user_id: SimpleNamespace(user_id=user_id, backend=self.foreign_backend)
        )
        Facades.from_backend = classmethod(
            lambda cls, user_id, backend: SimpleNamespace(user_id=user_id, backend=backend)
        )
        self.facades = Facades
        self.original_factory = Facades.__dict__["for_user"]


class _Case:
    def __init__(self, world, name, inverse=None, startup_error=None, close_error=None, construct_error=None):
        self.world, self.events = world, []
        world.active = self
        self.root = _Path(world, name)
        self.scheduler = object()
        self.pool = SimpleNamespace(close_all=Mock(side_effect=self.close))
        self.backend = SimpleNamespace(get_pool=lambda: self.pool)
        self.close_error = close_error
        self.closed = False
        self.constructor = Mock(side_effect=construct_error) if construct_error else Mock(return_value=self.backend)
        self.app = SimpleNamespace(dependency_overrides={})
        self.client = object()
        self.scope = _Scope(world.environment)

        @contextmanager
        def client(app):
            if app is not self.app:
                raise AssertionError("wrong client owner")
            self.events.append("client-enter")
            try:
                yield self.client
            finally:
                self.events.append("client-exit")

        def reload(app):
            if startup_error:
                raise startup_error
            return app

        def refused_reset(path, *, ignore_errors=False):
            if not ignore_errors:
                raise PermissionError("modeled deletion refusal")

        namespace = {
            "Path": SimpleNamespace(cwd=lambda: _Path(world, "fixed-cwd")),
            "shutil": SimpleNamespace(rmtree=refused_reset),
            "os": SimpleNamespace(environ=world.environment),
            "settings": world.settings,
            "reading_digest_scheduler": world.scheduler,
            "CollectionsDatabase": world.facades,
            "SQLiteBackend": self.constructor,
            "DatabaseConfig": SimpleNamespace,
            "BackendType": SimpleNamespace(SQLITE="sqlite"),
            "DatabasePaths": SimpleNamespace(
                get_media_db_path=lambda uid: _Path(
                    world, world.environment["USER_DB_BASE_DIR"] + "/" + str(uid) + "/Media_DB_v2.db"
                )
            ),
            "app_main": SimpleNamespace(app=self.app),
            "importlib": SimpleNamespace(reload=reload),
            "TestClient": client,
            "get_request_user": object(),
            "User": SimpleNamespace,
            "foreign_backend": world.foreign_backend,
        }
        fixture = _actual_function(SOURCE, "client_with_user", namespace, inverse)
        supplied = {"monkeypatch": self.scope, "tmp_path": self.root}
        self.generator = fixture(**{name: supplied[name] for name in inspect.signature(fixture).parameters})

    def close(self):
        self.events.append("backend-close")
        if self.close_error:
            raise self.close_error
        self.closed = True

    def finish(self):
        self.generator.close()


@contextmanager
def _fixture(world=None, name="case-a", **kwargs):
    world = world or _World()
    case = _Case(world, name, **kwargs)
    try:
        yielded = next(case.generator)
        if yielded is not case.client:
            raise AssertionError("wrong yielded client")
        yield case
    finally:
        try:
            case.finish()
        finally:
            case.scope.stack.close()


class ReadingDigestFixtureOwnershipTests(unittest.TestCase):
    def assert_restored(self, case):
        world = case.world
        self.assertEqual(world.environment, world.initial_environment)
        self.assertIs(world.facades.__dict__["for_user"], world.original_factory)
        self.assertIs(world.scheduler._INSTANCE, world.foreign_scheduler)
        if world.setting is _ABSENT:
            self.assertFalse(hasattr(world.settings, "USER_DB_BASE_DIR"))
        else:
            self.assertEqual(world.settings.USER_DB_BASE_DIR, world.setting)
        world.foreign_pool.close_all.assert_not_called()

    def test_roots_are_unique_when_the_old_ignored_reset_cannot_remove_state(self):
        world = _World()
        with _fixture(world, "case-a"):
            first_root = world.environment["USER_DB_BASE_DIR"]
            world.markers.add(first_root)
        with _fixture(world, "case-b"):
            self.assertNotIn(world.environment["USER_DB_BASE_DIR"], world.markers)
            self.assertEqual(world.environment["USER_DB_BASE_DIR"], "case-b/reading_digest")

    def assert_owned(self, case):
        self.assertIs(case.world.facades.for_user(222).backend, case.backend)
        self.assertIs(case.world.facades.for_user(333).backend, case.world.foreign_backend)
        self.assertIs(case.world.scheduler.get_reading_digest_scheduler(), case.scheduler)
        self.assertFalse(case.closed)
        self.assertEqual(case.events, ["client-enter"])
        case.finish()
        self.assertTrue(case.closed)
        case.pool.close_all.assert_called_once_with()
        self.assertEqual(case.events, ["client-enter", "client-exit", "backend-close"])
        self.assert_restored(case)

    def test_owned_backend_closes_after_client_and_foreign_owners_are_restored(self):
        with _fixture() as case:
            self.assert_owned(case)
            config = case.constructor.call_args.args[0]
            self.assertEqual(config.sqlite_path, "case-a/reading_digest/222/Media_DB_v2.db")
            self.assertEqual(config.backend_type, "sqlite")
            self.assertEqual(case.world.environment, case.world.initial_environment)

    def test_missing_none_and_existing_settings_restore_before_outer_finalizers(self):
        for setting in (_ABSENT, None, "prior-settings"):
            with self.subTest(setting=setting is _ABSENT), _fixture(_World(setting)) as case:
                case.finish()
                self.assert_restored(case)

    def test_body_error_keeps_identity_and_retires_owned_backend(self):
        error = RuntimeError("controlled fixture body error")
        with _fixture() as case:
            with self.assertRaises(RuntimeError) as caught:
                case.generator.throw(error)
            self.assertIs(caught.exception, error)
            self.assertTrue(case.closed)
            self.assert_restored(case)

    def test_startup_or_constructor_failure_restores_foreign_state(self):
        for boundary in ("startup_error", "construct_error"):
            world = _World()
            error = RuntimeError("controlled setup error")
            with self.subTest(boundary=boundary), self.assertRaises(RuntimeError) as caught:
                with _fixture(world, **{boundary: error}):
                    self.fail("setup unexpectedly yielded")
            self.assertIs(caught.exception, error)
            self.assert_restored(world.active)
            self.assertEqual(world.active.pool.close_all.call_count, int(boundary == "startup_error"))

    def test_close_failure_is_visible_and_still_restores_foreign_state(self):
        error = RuntimeError("controlled owned close error")
        with _fixture(close_error=error) as case:
            with self.assertRaises(RuntimeError) as caught:
                case.finish()
            self.assertIs(caught.exception, error)
            self.assertFalse(case.closed)
            self.assert_restored(case)

    def test_retained_scheduler_missing_close_and_foreign_close_are_detected(self):
        for inverse in ("retain_scheduler", "omit_close", "foreign_close"):
            with self.subTest(inverse=inverse), _fixture(inverse=inverse) as case:
                with self.assertRaises(AssertionError):
                    self.assert_owned(case)
                if inverse == "retain_scheduler":
                    self.assertIs(case.world.scheduler._INSTANCE, case.world.foreign_scheduler)
                    self.assertEqual(case.events, ["client-enter"])
                else:
                    self.assertEqual(case.events, ["client-enter", "client-exit"])
                    self.assertFalse(case.closed)
                    case.pool.close_all.assert_not_called()
                self.assertEqual(case.world.foreign_pool.close_all.call_count, int(inverse == "foreign_close"))

    def test_reused_root_is_detected(self):
        world = _World()
        with _fixture(world, "case-a", inverse="reuse_root"):
            world.markers.add(world.environment["USER_DB_BASE_DIR"])
        with _fixture(world, "case-b", inverse="reuse_root"):
            with self.assertRaises(AssertionError):
                self.assertNotIn(world.environment["USER_DB_BASE_DIR"], world.markers)

    def test_zz_no_runtime_start_was_attempted(self):
        self.assertEqual(_attempts, [])


if __name__ == "__main__":
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        root = name.partition(".")[0]
        if root not in sys.stdlib_module_names | {"__main__"} or name.startswith("tldw_Server_API"):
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
