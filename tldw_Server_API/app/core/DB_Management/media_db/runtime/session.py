"""Request-scoped session helpers for the Media DB package."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseBackend,
    DatabaseConfig,
    DatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory,
    release_managed_backend,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    is_factory_managed_backend as is_factory_managed_backend,
)

DatabaseFactory = Callable[..., object]


def _load_default_media_database_factory() -> DatabaseFactory:
    """Load the default Media DB constructor on demand."""
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.factory import (
        _load_media_database_cls,
    )

    return _load_media_database_cls()


def _create_sqlite_backend(db_path: str, client_id: str) -> DatabaseBackend:
    """Create the shared SQLite backend used by request-scoped Media DB wrappers."""
    return DatabaseBackendFactory.create_backend(
        DatabaseConfig(
            backend_type=BackendType.SQLITE,
            sqlite_path=db_path,
            client_id=client_id,
        )
    )


@dataclass(slots=True)
class MediaDbSession:
    """Request-scoped wrapper around a Media DB handle.

    The wrapped ``database`` object owns the actual backend resources. Callers
    use this object as a thin proxy and normally do not manage backend cleanup
    directly; request teardown should call ``release_context_connection()`` so
    pooled or context-bound connections can be released when supported.
    """

    db_path: str
    client_id: str
    database: object
    org_id: int | None = None
    team_id: int | None = None
    owns_backend_resources: bool = False

    def __getattr__(self, item: str) -> object:
        """Delegate attribute access to the wrapped database implementation."""
        return getattr(self.database, item)

    def can_offload_read(self) -> bool:
        """A separate connection can serve reads outside caller-owned transactions and private SQLite anchors."""
        db = self.database
        current_transaction = getattr(db, "_get_txn_conn", None)
        if not callable(current_transaction) or current_transaction() is not None:
            return False
        return not (getattr(db, "backend_type", None) == BackendType.SQLITE and getattr(db, "is_memory_db", False))

    @contextmanager
    def worker_connection_scope(self) -> Iterator[None]:
        """Keep tenant and auth scope while isolating connections in a copied worker context."""
        db: Any = self.database
        with ExitStack() as resources:
            if not isinstance(getattr(db, "_txn_conn_var", None), ContextVar):
                # Injected database implementations own their connection bookkeeping.
                resources.callback(self.release_context_connection)
                yield
                return
            for variable, initial in (
                (db._txn_conn_var, None),
                (db._tx_depth_var, 0),
                (db._persistent_conn_var, None),
            ):
                resources.callback(variable.reset, variable.set(initial))
            if db.backend_type == BackendType.SQLITE:
                # Only this worker's pooled handle can be released. An in-memory
                # database's persistent anchor belongs to the original request.
                resources.callback(db.backend.get_pool().clear_thread_local_connection)
            else:
                resources.callback(db.release_context_connection)
            yield

    def release_context_connection(self) -> None:
        """Release any request-bound connection held by the wrapped database."""
        release = getattr(self.database, "release_context_connection", None)
        if callable(release):
            release()
        close_connection = getattr(self.database, "close_connection", None)
        if callable(close_connection):
            with suppress(AttributeError, OSError, RuntimeError, TypeError, ValueError):
                close_connection()


@dataclass(slots=True)
class MediaDbFactory:
    """Factory for request-scoped ``MediaDbSession`` handles.

    The factory caches constructor inputs for a specific content database path
    and optionally owns a shared backend (for example a SQLite backend created
    once per process). Each ``for_request()`` call returns a fresh session that
    applies request-local ``org_id`` and ``team_id`` overrides to the wrapped
    database handle.
    """

    db_path: str
    client_id: str
    backend: DatabaseBackend | None = None
    database_factory: DatabaseFactory | None = None

    @classmethod
    def for_sqlite_path(cls, db_path: str, client_id: str) -> MediaDbFactory:
        """Create a factory that owns a shared SQLite backend for one DB path."""
        return cls(
            db_path=db_path,
            client_id=client_id,
            backend=_create_sqlite_backend(db_path, client_id),
        )

    def for_request(
        self,
        *,
        org_id: int | None = None,
        team_id: int | None = None,
    ) -> MediaDbSession:
        """Create a fresh request-scoped session for this content database.

        The returned session wraps a newly constructed Media DB object. When the
        wrapped object exposes ``default_org_id`` or ``default_team_id``, those
        request-scoped overrides are applied before the session is returned.
        Callers should release request-bound connections via the session during
        request teardown rather than closing the shared factory backend.
        """

        database_factory = self.database_factory
        if database_factory is None:
            database_factory = _load_default_media_database_factory()

        if self.backend is not None:
            database = database_factory(
                db_path=self.db_path,
                client_id=self.client_id,
                backend=self.backend,
            )
        else:
            database = database_factory(
                db_path=self.db_path,
                client_id=self.client_id,
            )

        if hasattr(database, "default_org_id"):
            database.default_org_id = org_id
        if hasattr(database, "default_team_id"):
            database.default_team_id = team_id

        return MediaDbSession(
            db_path=self.db_path,
            client_id=self.client_id,
            database=database,
            org_id=org_id,
            team_id=team_id,
            owns_backend_resources=self.backend is None,
        )

    def close(self) -> None:
        """Close any pooled backend resources owned by this factory."""
        backend = self.backend
        if backend is None:
            return
        self.backend = None
        # Retirement removes the registry entry while central cleanup owns the pool.
        if (
            getattr(backend, "backend_type", None) == BackendType.SQLITE
            and (getattr(backend, "_retired", False) or release_managed_backend(backend))
        ):
            return
        try:
            backend.get_pool().close_all()
        # DatabaseError: a registry reset already retired this backend and owns
        # closing its pool; there is nothing left for the factory to close.
        except (AttributeError, DatabaseError, OSError, RuntimeError, TypeError, ValueError):
            return
