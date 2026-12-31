"""Separate live AuthNZ checks from the deprecated local ACL implementation."""

import sqlite3
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import require_project_access
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.auth_permissions import (
    Permission,
    PermissionManager,
    Role,
)


@pytest.mark.asyncio
async def test_live_project_requires_owner_or_admin():
    """Live checks use the authenticated owner, independently of legacy ACLs."""
    db = Mock()
    db.get_project.return_value = {"user_id": "7"}
    with pytest.raises(HTTPException) as exc:
        await require_project_access(1, {"user_id": "8", "is_admin": False}, db)
    assert exc.value.status_code == 403
    assert await require_project_access(1, {"user_id": "7", "is_admin": False}, db)
    assert await require_project_access(1, {"user_id": "8", "is_admin": True}, db)


@pytest.fixture
def legacy_acl():
    """Model the legacy SQLite users and current project ownership column."""
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE prompt_studio_users(id INTEGER, role TEXT, is_active INTEGER);
        CREATE TABLE prompt_studio_projects(id INTEGER, user_id TEXT, deleted INTEGER);
        CREATE TABLE prompt_studio_project_permissions(
            project_id INTEGER, user_id INTEGER, role TEXT, permissions TEXT, granted_by INTEGER,
            UNIQUE(project_id, user_id));
        CREATE TABLE prompt_studio_audit_log(
            user_id INTEGER, action TEXT, resource_type TEXT, resource_id INTEGER,
            details TEXT, ip_address TEXT);
        INSERT INTO prompt_studio_users VALUES
            (7, 'editor', 1), (8, 'editor', 1), (9, 'admin', 0), (10, 'admin', 1);
        INSERT INTO prompt_studio_projects VALUES (1, '7', 0), (2, '7', 1);
    """)
    db = Mock()
    db.transaction.return_value = conn
    try:
        yield PermissionManager(db), conn
    finally:
        conn.close()


@pytest.mark.parametrize(("actor", "project"), [(8, 1), (9, 1), (7, 2), (10, 3)])
@pytest.mark.parametrize("revoke", [False, True])
def test_legacy_acl_denies_unqualified_changes(legacy_acl, actor, project, revoke):
    """Only an active manager of a live project may change its grants."""
    manager, _ = legacy_acl
    with pytest.raises(PermissionError):
        if revoke:
            manager.revoke_project_access(project, 8, actor)
        else:
            manager.grant_project_access(project, 8, Role.VIEWER, actor)


def test_legacy_project_checks_follow_explicit_grants(legacy_acl):
    """Global editor defaults cannot override a project-specific read grant."""
    manager, conn = legacy_acl
    assert not manager.check_permission(8, Permission.PROJECT_READ, "project", 1)
    manager.grant_project_access(1, 8, Role.VIEWER, 7)
    assert manager.check_permission(8, Permission.PROJECT_READ, "project", 1)
    assert not manager.check_permission(8, Permission.PROJECT_UPDATE, "project", 1)
    manager.revoke_project_access(1, 8, 10)
    assert not manager.check_permission(8, Permission.PROJECT_READ, "project", 1)
    manager.grant_project_access(1, 8, Role.VIEWER, 7)
    conn.execute("UPDATE prompt_studio_projects SET deleted = 1")
    assert not manager.check_permission(8, Permission.PROJECT_READ, "project", 1)
