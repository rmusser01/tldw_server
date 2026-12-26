-- Tool Catalogs (MCP) - PostgreSQL DDL and upgrade
-- This file can be applied after the core AuthNZ schema to add tool catalog tables.

BEGIN;

-- tool_catalogs: scoped by (org_id, team_id) with name unique per scope
CREATE TABLE IF NOT EXISTS tool_catalogs (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NULL,
    org_id INTEGER NULL REFERENCES organizations(id) ON DELETE RESTRICT,
    team_id INTEGER NULL REFERENCES teams(id) ON DELETE RESTRICT,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_tool_catalogs_scope UNIQUE (name, org_id, team_id)
);

CREATE INDEX IF NOT EXISTS idx_tool_catalogs_org_team ON tool_catalogs(org_id, team_id);
CREATE INDEX IF NOT EXISTS idx_tool_catalogs_name ON tool_catalogs(name);

-- tool_catalog_entries
CREATE TABLE IF NOT EXISTS tool_catalog_entries (
    id SERIAL PRIMARY KEY,
    catalog_id INTEGER NOT NULL REFERENCES tool_catalogs(id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    module_id TEXT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_tool_catalog_entries UNIQUE (catalog_id, tool_name)
);

CREATE INDEX IF NOT EXISTS idx_tool_catalog_entries_catalog ON tool_catalog_entries(catalog_id);
CREATE INDEX IF NOT EXISTS idx_tool_catalog_entries_tool ON tool_catalog_entries(tool_name);

-- Keep this upgrade aligned with DB_Management/tool_catalog_schema.py.
-- The ALTER locks the table before the preflight. Never merge tool grants.
ALTER TABLE tool_catalogs
    DROP CONSTRAINT IF EXISTS tool_catalogs_org_id_fkey,
    DROP CONSTRAINT IF EXISTS tool_catalogs_team_id_fkey,
    ADD CONSTRAINT tool_catalogs_org_id_fkey FOREIGN KEY (org_id) REFERENCES organizations(id) ON DELETE RESTRICT,
    ADD CONSTRAINT tool_catalogs_team_id_fkey FOREIGN KEY (team_id) REFERENCES teams(id) ON DELETE RESTRICT;

DO $catalog_upgrade$
DECLARE
    first_id INTEGER;
    last_id INTEGER;
BEGIN
    SELECT min(id), max(id) INTO first_id, last_id FROM tool_catalogs
    GROUP BY lower(name), org_id, team_id HAVING count(*) > 1
    ORDER BY min(id) LIMIT 1;
    IF FOUND THEN
        RAISE EXCEPTION 'Tool catalog IDs % and % have the same name and scope. Resolve duplicate names before upgrading.', first_id, last_id;
    END IF;
END;
$catalog_upgrade$;

CREATE UNIQUE INDEX IF NOT EXISTS uq_tool_catalogs_exact_name ON tool_catalogs
    (lower(name), (org_id IS NULL), (coalesce(org_id, 0)), (team_id IS NULL), (coalesce(team_id, 0)));
COMMIT;
