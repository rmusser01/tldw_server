"""Owner-only tables that hang off a workspace, with matching checks on both engines (ADR-359, ADR-360)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .owned_workspace_schema import verify_tenant_policies


@dataclass(frozen=True)
class PrivateSchema:
    """One feature's tables. Put each table constraint on its own line, so PostgreSQL drift can be checked."""

    label: str
    policy: str
    tables: dict[str, str]
    indexes: dict[str, tuple[str, str]]

    def statements(self, postgres: bool) -> list[str]:
        """Build the same private keys on both engines and force owner checks on shared databases."""
        ddl = [f"CREATE TABLE {name} ({body})" for name, body in self.tables.items()]
        ddl.extend(f"CREATE INDEX {name} ON {table} ({columns})" for name, (table, columns) in self.indexes.items())
        if postgres:
            owner = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
            for name in self.tables:
                ddl.extend(
                    (
                        f"ALTER TABLE {name} ENABLE ROW LEVEL SECURITY",
                        f"ALTER TABLE {name} FORCE ROW LEVEL SECURITY",
                        f"CREATE POLICY {self.policy} ON {name} USING ({owner}) WITH CHECK ({owner})",
                    )
                )
        return ddl

    def verify_sqlite(self, conn: Any) -> None:
        """Reject drift instead of silently replacing damaged private records."""
        from ..ChaChaNotes_DB import SchemaError

        for ddl in self.statements(False):
            row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (ddl.split()[2],)).fetchone()
            if not row or row[0].split() != ddl.split():
                raise SchemaError(f"Incomplete SQLite {self.label} schema.")

    def verify_postgres(self, ctx: Any, conn: Any) -> None:
        """Check tenant policies, scoped keys and required indexes with catalog-only reads."""
        from ..ChaChaNotes_DB import SchemaError

        verify_tenant_policies(ctx, conn, tuple(self.tables), self.policy)
        keys = ctx.backend.execute(
            """SELECT t.relname, pg_get_constraintdef(c.oid) AS definition
               FROM pg_constraint c JOIN pg_class t ON t.oid=c.conrelid
               WHERE t.relnamespace=current_schema()::regnamespace AND t.relname=ANY(%s)
                 AND c.contype IN ('p','u','f') AND c.convalidated""",
            (list(self.tables),),
            connection=conn,
        ).rows
        actual = {(row["relname"], row["definition"].replace(" ", "")) for row in keys}
        for table, body in self.tables.items():
            for definition in body.split(",\n"):
                definition = definition.strip()
                if definition.startswith(("PRIMARY KEY", "UNIQUE", "FOREIGN KEY")):
                    if (table, "".join(definition.split())) not in actual:
                        raise SchemaError(f"Incomplete PostgreSQL {self.label} keys.")
        indexes = ctx.backend.execute(
            """SELECT t.relname, i.relname AS name, pg_get_indexdef(i.oid) AS definition
               FROM pg_index x JOIN pg_class i ON i.oid=x.indexrelid JOIN pg_class t ON t.oid=x.indrelid
               WHERE t.relnamespace=current_schema()::regnamespace AND x.indisvalid AND i.relname=ANY(%s)""",
            (list(self.indexes),),
            connection=conn,
        ).rows
        found = {(row["name"], row["relname"]): row["definition"] for row in indexes}
        for name, (table, columns) in self.indexes.items():
            if not found.get((name, table), "").endswith(f"({columns})"):
                raise SchemaError(f"Incomplete PostgreSQL {self.label} indexes.")
