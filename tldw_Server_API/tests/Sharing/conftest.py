"""Shared fixtures for Sharing module tests."""
from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager

import pytest

from tldw_Server_API.app.core.AuthNZ.migrations import (
    migration_001_create_users_table,
    migration_016_create_orgs_teams,
    migration_077_create_sharing_tables,
    migration_087_expand_share_tokens_resource_type_for_prototypes,
    migration_111_create_share_library_links,
    migration_114_sharing_keys,
)


class _FakePool:
    """Minimal DatabasePool stand-in backed by an in-memory SQLite connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @asynccontextmanager
    async def transaction(self):
        # The existing fixture uses a synchronous in-memory database. Adapt its
        # cursor interface without moving the transaction to a different database.
        class Cursor:
            def __init__(self, cursor):
                self.cursor = cursor

            async def fetchone(self):
                return self.cursor.fetchone()

            async def fetchall(self):
                return self.cursor.fetchall()

        class Connection:
            async def execute(inner_self, sql, params=()):
                cursor = self._conn.cursor()
                cursor.row_factory = sqlite3.Row
                return Cursor(cursor.execute(sql, params))

        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            yield Connection()

    acquire_statement_autocommit = transaction

    async def execute(self, sql: str, params: tuple = ()) -> None:
        self._conn.execute(sql, params)
        self._conn.commit()

    async def fetchone(self, sql: str, params: tuple = ()) -> dict | None:
        cur = self._conn.execute(sql, params)
        row = cur.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in cur.description]
        return dict(zip(cols, row, strict=True))

    async def fetchall(self, sql: str, params: tuple = ()) -> list[dict]:
        cur = self._conn.execute(sql, params)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in rows]


@pytest.fixture
def sharing_db():
    """In-memory SQLite database with sharing + users tables."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    migration_001_create_users_table(conn)
    # Seed a test user
    conn.execute(
        "INSERT INTO users (id, username, email, password_hash) VALUES (1, 'alice', 'alice@test.com', 'hash')"
    )
    conn.execute(
        "INSERT INTO users (id, username, email, password_hash) VALUES (2, 'bob', 'bob@test.com', 'hash')"
    )
    conn.commit()
    migration_016_create_orgs_teams(conn)
    conn.execute(
        "INSERT INTO organizations (id, name, slug, owner_user_id) VALUES (5, 'Test org', 'test-org', 2)"
    )
    conn.execute(
        "INSERT INTO teams (id, org_id, name, slug) VALUES (10, 5, 'Test team', 'test-team')"
    )
    conn.execute("INSERT INTO org_members (org_id, user_id, status) VALUES (5, 1, 'active')")
    conn.execute("INSERT INTO team_members (team_id, user_id, status) VALUES (10, 1, 'active')")
    # Bob is the recipient these tests resolve shares as. He was never actually
    # added to the team, which went unnoticed while the resolver looked shares
    # up by primary key and never checked membership. User 3 remains the
    # non-member the denial tests use.
    conn.execute("INSERT INTO team_members (team_id, user_id, status) VALUES (10, 2, 'active')")
    conn.commit()
    migration_077_create_sharing_tables(conn)
    migration_087_expand_share_tokens_resource_type_for_prototypes(conn)
    migration_111_create_share_library_links(conn)
    migration_114_sharing_keys(conn)
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def fake_pool(sharing_db):
    """FakePool wrapping the in-memory sharing DB."""
    return _FakePool(sharing_db)


@pytest.fixture
def repo(fake_pool):
    """SharedWorkspaceRepo using the fake pool."""
    from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
    return SharedWorkspaceRepo(db_pool=fake_pool)
