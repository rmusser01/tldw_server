"""Earlier schemas needed by synthetic AuthNZ snapshots that upgrade to the latest version."""

import sqlite3

from tldw_Server_API.app.core.AuthNZ.migrations import (
    migration_056_create_mcp_hub_policy_tables,
    migration_061_add_mcp_path_scope_objects_and_assignment_workspaces,
    migration_077_create_sharing_tables,
)


def create_legacy_policy_and_sharing_tables(conn: sqlite3.Connection) -> None:
    """Provide the published MCP and sharing tables that later migrations alter in place."""
    migration_056_create_mcp_hub_policy_tables(conn)
    migration_061_add_mcp_path_scope_objects_and_assignment_workspaces(conn)
    migration_077_create_sharing_tables(conn)
