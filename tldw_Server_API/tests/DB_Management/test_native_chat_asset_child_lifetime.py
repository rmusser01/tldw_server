"""Pure source-bound controls for the native publication child's owned lifetime."""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

CHILD_SOURCE = Path(__file__).with_name("test_native_chat_asset_io.py")
DB_SOURCE = Path(__file__).resolve().parents[2] / "app/core/DB_Management/ChaChaNotes_DB.py"
BACKENDS = SimpleNamespace(SQLITE="sqlite", POSTGRESQL="postgresql")


def definitions(path, names, namespace, *, class_name=None):
    """Select only literal checked-in definitions; never import application setup."""
    allowed = {
        (CHILD_SOURCE, None): {"_child_physical_publisher", "_chunk", "_publish"},
        (DB_SOURCE, "CharactersRAGDB"): {"close_all_connections", "_resolve_backend"},
    }
    assert set(names) <= allowed[(path, class_name)]
    tree = ast.parse(path.read_bytes(), filename=str(path))
    body = tree.body
    if class_name is not None:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    selected = [copy.deepcopy(node) for node in body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == set(names)
    for node in selected:
        assert not node.decorator_list
        if node.name == "_child_physical_publisher":
            imports = [statement for statement in node.body if isinstance(statement, ast.ImportFrom)]
            assert [(item.module, [name.name for name in item.names]) for item in imports] == [
                ("tldw_Server_API.app.core.Chat.native_chat_assets", ["NativeChatAssetIO"]),
                ("tldw_Server_API.app.core.Sync.v2", ["blob_store"]),
            ]
            node.body = [statement for statement in node.body if statement not in imports]
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(module))
    # Only the fixed child/public ownership methods above execute with fixed fake globals.
    exec(compile(module, "fixed-native-child-lifetime", "exec"), namespace)
    return namespace


def ownership_methods():
    return definitions(
        DB_SOURCE,
        {"close_all_connections", "_resolve_backend"},
        {
            "BackendType": BACKENDS,
            "contextlib": contextlib,
            "threading": SimpleNamespace(local=object),
            "is_factory_managed_backend": lambda backend: False,
            "_CHACHA_NONCRITICAL_EXCEPTIONS": (RuntimeError, AttributeError),
            "logger": SimpleNamespace(warning=lambda *args: None),
        },
        class_name="CharactersRAGDB",
    )


class CleanupFailure(BaseException):
    pass


class Boundary:
    """Fixed fake resource owners; deliberately never model process liveness."""

    def __init__(self, engine="postgresql", publication_error=None, cleanup_error=None, channel_error=None):
        self.engine = engine
        self.publication_error = publication_error
        self.cleanup_error = cleanup_error
        self.channel_error = channel_error
        self.events = []
        self.pool_closed = False
        self.checkout_retired = False
        self.channel_closed = False
        self.messages = []
        self.methods = ownership_methods()
        owner = self

        class Pool:
            def close_all(self):
                owner.events.append("pool_close")
                if owner.cleanup_error is not None:
                    raise owner.cleanup_error
                owner.pool_closed = True

        pool = Pool()

        class Backend:
            backend_type = engine

            def get_pool(self):
                return pool

        self.backend = Backend()

        class Database:
            def __init__(self, **kwargs):
                owner.events.append("db_construct")
                self.backend = kwargs.get("backend", owner.backend)
                self.backend_type = self.backend.backend_type
                self._uses_shared_content_backend = False
                self._local = object()

            def close_connection(self):
                owner.events.append("checkout_return")
                owner.checkout_retired = True

            def _discard_legacy_checkout(self):
                owner.events.append("checkout_discard")
                owner.checkout_retired = True

        Database.close_all_connections = self.methods["close_all_connections"]
        self.database = Database

        class Channel:
            def send(self, value):
                owner.messages.append(value)

            def recv(self):
                return "publish"

            def close(self):
                owner.events.append("pipe_close")
                if owner.channel_error is not None:
                    raise owner.channel_error
                owner.channel_closed = True

        self.channel = Channel()
        self.blob_store = SimpleNamespace(
            _publish_native_file_at=lambda handle, **kwargs: owner.events.append("publish_bytes")
        )

        class IO:
            def __init__(self, db, *, user_id):
                self.db = db

            def write_chunk(self, *args, **kwargs):
                return self.perform("piece.part")

            def publish(self, *args, **kwargs):
                return self.perform("final.blob")

            def perform(self, name):
                owner.blob_store._publish_native_file_at(object(), name=name, temporary="fixed-temporary")
                if owner.publication_error is not None:
                    raise owner.publication_error
                return "fixed-result"

        self.namespace = definitions(
            CHILD_SOURCE,
            {"_child_physical_publisher", "_chunk", "_publish"},
            {
                "NativeChatAssetIO": IO,
                "blob_store": self.blob_store,
                "CharactersRAGDB": Database,
                "DatabaseBackendFactory": SimpleNamespace(create_backend=lambda config: owner.backend),
                "DatabasePaths": type("FixedPaths", (), {}),
                "Path": Path,
                "hashlib": hashlib,
                "PAYLOAD": b"native retained bytes",
                "owner": object,
            },
        )

    def run(self, stage):
        return self.namespace["_child_physical_publisher"](
            "fixed-db",
            "fixed-root",
            3,
            stage,
            False,
            object() if self.engine == BACKENDS.POSTGRESQL else None,
            self.channel,
        )


@pytest.mark.parametrize("shared", [False, True])
def test_real_close_all_respects_private_and_shared_pg_ownership(shared):
    boundary = Boundary()
    database = boundary.database(backend=boundary.backend)
    database._uses_shared_content_backend = shared
    database.close_all_connections()
    expected = ["db_construct", "checkout_return"] if shared else ["db_construct", "checkout_discard", "pool_close"]
    assert boundary.events == expected
    assert boundary.pool_closed is (not shared)


def test_real_backend_resolution_treats_explicit_backend_as_private():
    namespace = ownership_methods()
    database = SimpleNamespace(_owner_managed_backend=True)
    backend = object()
    returned = namespace["_resolve_backend"](database, backend=backend, config=None)
    assert returned == (backend, False) and database._owner_managed_backend is False


@pytest.mark.parametrize("stage", ["chunk", "final"])
@pytest.mark.parametrize("fails", [False, True])
def test_actual_pg_child_closes_its_owned_pool_and_pipe(stage, fails):
    failure = RuntimeError("fixed publication failure") if fails else None
    boundary = Boundary(publication_error=failure)
    if fails:
        with pytest.raises(RuntimeError) as caught:
            boundary.run(stage)
        assert caught.value is failure
    else:
        boundary.run(stage)
        assert boundary.messages[-1] == ("completed", "fixed-result")
    assert boundary.pool_closed is True
    assert boundary.checkout_retired is boundary.channel_closed is True


@pytest.mark.parametrize("stage", ["chunk", "final"])
@pytest.mark.parametrize("primary_fails", [False, True])
@pytest.mark.parametrize("db_fails,pipe_fails", [(True, False), (False, True), (True, True)])
def test_cleanup_faults_preserve_primary_identity_and_close_attempt_order(stage, primary_fails, db_fails, pipe_fails):
    primary = RuntimeError("fixed primary publication failure") if primary_fails else None
    db_error = CleanupFailure("fixed DB cleanup failure") if db_fails else None
    pipe_error = CleanupFailure("fixed pipe cleanup failure") if pipe_fails else None
    failures = [error for error in (db_error, pipe_error) if error is not None]
    boundary = Boundary(publication_error=primary, cleanup_error=db_error, channel_error=pipe_error)
    expected = RuntimeError if primary is not None else CleanupFailure
    with pytest.raises(expected) as caught:
        boundary.run(stage)
    if primary is not None:
        assert caught.value is primary
        cleanup = caught.value.__cause__
    else:
        cleanup = caught.value
    if len(failures) == 1:
        assert cleanup is failures[0]
    else:
        assert cleanup is failures[0]
        assert cleanup.__cause__ is failures[1]
    assert boundary.events[-3:] == ["checkout_discard", "pool_close", "pipe_close"]
    assert boundary.pool_closed is (not db_fails)
    assert boundary.channel_closed is (not pipe_fails)


@pytest.mark.parametrize("stage", ["chunk", "final"])
@pytest.mark.parametrize("origin", ["cause", "context", "both"])
def test_cleanup_faults_preserve_original_publication_cause_and_context(stage, origin):
    primary = ValueError("fixed publication failure")
    context = OSError("fixed original context")
    cause = context if origin == "cause" else OSError("fixed original explicit cause")
    try:
        raise context
    except OSError:
        try:
            if origin == "context":
                raise primary
            raise primary from cause
        except ValueError:
            pass
    original_cause = primary.__cause__
    original_context = primary.__context__
    original_suppression = primary.__suppress_context__
    db_error, pipe_error = CleanupFailure("fixed DB cleanup"), CleanupFailure("fixed pipe cleanup")
    boundary = Boundary(publication_error=primary, cleanup_error=db_error, channel_error=pipe_error)
    with pytest.raises(ValueError) as caught:
        boundary.run(stage)
    assert caught.value is primary
    assert primary.__cause__ is original_cause
    assert primary.__context__ is original_context and primary.__suppress_context__ is original_suppression
    visible_origin = original_cause if original_cause is not None else original_context
    assert visible_origin.__cause__ is db_error and db_error.__cause__ is pipe_error
    assert boundary.events[-3:] == ["checkout_discard", "pool_close", "pipe_close"]


@pytest.mark.parametrize("stage", ["chunk", "final"])
def test_cleanup_faults_retain_their_own_existing_causes(stage):
    primary = ValueError("fixed primary")
    original = OSError("fixed original cause")
    primary.__cause__ = original
    db_error, pipe_error = CleanupFailure("fixed DB cleanup"), CleanupFailure("fixed pipe cleanup")
    db_cause, pipe_cause = OSError("fixed DB cause"), OSError("fixed pipe cause")
    db_error.__cause__, pipe_error.__cause__ = db_cause, pipe_cause
    boundary = Boundary(publication_error=primary, cleanup_error=db_error, channel_error=pipe_error)
    with pytest.raises(ValueError) as caught:
        boundary.run(stage)
    assert caught.value is primary and primary.__cause__ is original
    assert original.__cause__ is db_error and db_error.__cause__ is db_cause
    assert db_cause.__cause__ is pipe_error and pipe_error.__cause__ is pipe_cause
    assert boundary.events[-3:] == ["checkout_discard", "pool_close", "pipe_close"]


@pytest.mark.parametrize("stage", ["chunk", "final"])
def test_cleanup_does_not_expose_intentionally_suppressed_original_context(stage):
    primary, context = ValueError("fixed primary"), OSError("fixed suppressed context")
    try:
        raise context
    except OSError:
        try:
            raise primary from None
        except ValueError:
            pass
    db_error, pipe_error = CleanupFailure("fixed DB cleanup"), CleanupFailure("fixed pipe cleanup")
    boundary = Boundary(publication_error=primary, cleanup_error=db_error, channel_error=pipe_error)
    with pytest.raises(ValueError) as caught:
        boundary.run(stage)
    assert caught.value is primary and primary.__context__ is context and primary.__suppress_context__ is True
    assert primary.__cause__ is db_error and db_error.__cause__ is pipe_error
    assert pipe_error.__cause__ is None


@pytest.mark.parametrize("stage", ["chunk", "final"])
def test_cleanup_retains_original_evidence_even_with_an_existing_cause_cycle(stage):
    primary, original = ValueError("fixed primary"), OSError("fixed original")
    primary.__cause__, original.__cause__ = original, primary
    db_error, pipe_error = CleanupFailure("fixed DB cleanup"), CleanupFailure("fixed pipe cleanup")
    boundary = Boundary(publication_error=primary, cleanup_error=db_error, channel_error=pipe_error)
    with pytest.raises(ValueError) as caught:
        boundary.run(stage)
    pending, found = [caught.value], set()
    while pending:
        error = pending.pop()
        if id(error) in found:
            continue
        found.add(id(error))
        pending.extend(value for value in (error.__cause__, error.__context__) if value is not None)
    assert caught.value is primary and primary.__cause__ is original
    assert found == {id(value) for value in (primary, original, db_error, pipe_error)}
    assert boundary.events[-3:] == ["checkout_discard", "pool_close", "pipe_close"]


@pytest.mark.parametrize("stage", ["chunk", "final"])
def test_cleanup_retains_all_objects_when_original_cause_is_shared(stage):
    primary, original = ValueError("fixed primary"), OSError("fixed shared cause")
    primary.__cause__ = original
    db_error, pipe_error = CleanupFailure("fixed DB cleanup"), CleanupFailure("fixed pipe cleanup")
    db_error.__cause__ = pipe_error.__cause__ = original
    boundary = Boundary(publication_error=primary, cleanup_error=db_error, channel_error=pipe_error)
    with pytest.raises(ValueError) as caught:
        boundary.run(stage)
    pending, found = [caught.value], set()
    while pending:
        error = pending.pop()
        if id(error) in found:
            continue
        found.add(id(error))
        pending.extend(value for value in (error.__cause__, error.__context__) if value is not None)
    assert caught.value is primary and primary.__cause__ is original
    assert found == {id(value) for value in (primary, original, db_error, pipe_error)}
    assert boundary.events[-3:] == ["checkout_discard", "pool_close", "pipe_close"]


@pytest.mark.parametrize("stage", ["chunk", "final"])
@pytest.mark.parametrize("fails", [False, True])
def test_actual_sqlite_child_retains_connection_pipe_and_publication_results(stage, fails):
    failure = RuntimeError("fixed publication failure") if fails else None
    boundary = Boundary(engine="sqlite", publication_error=failure)
    if fails:
        with pytest.raises(RuntimeError) as caught:
            boundary.run(stage)
        assert caught.value is failure
    else:
        boundary.run(stage)
        assert boundary.messages[-1] == ("completed", "fixed-result")
    assert boundary.checkout_retired is boundary.channel_closed is True
