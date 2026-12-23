-- Prompt Studio FTS5 external content contains only searchable (active) rows.
-- The SQLite schema upgrade installs these views, indexes and triggers atomically.

DROP TRIGGER IF EXISTS prompt_studio_projects_fts_insert;
DROP TRIGGER IF EXISTS prompt_studio_projects_fts_update;
DROP TRIGGER IF EXISTS prompt_studio_projects_fts_delete;
DROP TABLE IF EXISTS prompt_studio_projects_fts;

CREATE VIEW IF NOT EXISTS prompt_studio_projects_fts_content AS
SELECT id, name, description
FROM prompt_studio_projects
WHERE deleted = 0;

CREATE VIRTUAL TABLE prompt_studio_projects_fts USING fts5(
    name,
    description,
    content=prompt_studio_projects_fts_content,
    content_rowid=id
);
INSERT INTO prompt_studio_projects_fts(prompt_studio_projects_fts) VALUES ('rebuild');

CREATE TRIGGER prompt_studio_projects_fts_insert
AFTER INSERT ON prompt_studio_projects WHEN NEW.deleted = 0
BEGIN
    INSERT INTO prompt_studio_projects_fts(rowid, name, description)
    VALUES (NEW.id, NEW.name, NEW.description);
END;

CREATE TRIGGER prompt_studio_projects_fts_update
AFTER UPDATE OF id, name, description, deleted ON prompt_studio_projects
BEGIN
    INSERT INTO prompt_studio_projects_fts(prompt_studio_projects_fts, rowid, name, description)
    SELECT 'delete', OLD.id, OLD.name, OLD.description WHERE OLD.deleted = 0;
    INSERT INTO prompt_studio_projects_fts(rowid, name, description)
    SELECT NEW.id, NEW.name, NEW.description WHERE NEW.deleted = 0;
END;

CREATE TRIGGER prompt_studio_projects_fts_delete
AFTER DELETE ON prompt_studio_projects WHEN OLD.deleted = 0
BEGIN
    INSERT INTO prompt_studio_projects_fts(prompt_studio_projects_fts, rowid, name, description)
    VALUES ('delete', OLD.id, OLD.name, OLD.description);
END;

DROP TRIGGER IF EXISTS prompt_studio_prompts_fts_insert;
DROP TRIGGER IF EXISTS prompt_studio_prompts_fts_update;
DROP TRIGGER IF EXISTS prompt_studio_prompts_fts_delete;
DROP TABLE IF EXISTS prompt_studio_prompts_fts;

CREATE VIEW IF NOT EXISTS prompt_studio_prompts_fts_content AS
SELECT id, name, system_prompt, user_prompt
FROM prompt_studio_prompts
WHERE deleted = 0;

CREATE VIRTUAL TABLE prompt_studio_prompts_fts USING fts5(
    name,
    system_prompt,
    user_prompt,
    content=prompt_studio_prompts_fts_content,
    content_rowid=id
);
INSERT INTO prompt_studio_prompts_fts(prompt_studio_prompts_fts) VALUES ('rebuild');

CREATE TRIGGER prompt_studio_prompts_fts_insert
AFTER INSERT ON prompt_studio_prompts WHEN NEW.deleted = 0
BEGIN
    INSERT INTO prompt_studio_prompts_fts(rowid, name, system_prompt, user_prompt)
    VALUES (NEW.id, NEW.name, NEW.system_prompt, NEW.user_prompt);
END;

CREATE TRIGGER prompt_studio_prompts_fts_update
AFTER UPDATE OF id, name, system_prompt, user_prompt, deleted ON prompt_studio_prompts
BEGIN
    INSERT INTO prompt_studio_prompts_fts(prompt_studio_prompts_fts, rowid, name, system_prompt, user_prompt)
    SELECT 'delete', OLD.id, OLD.name, OLD.system_prompt, OLD.user_prompt WHERE OLD.deleted = 0;
    INSERT INTO prompt_studio_prompts_fts(rowid, name, system_prompt, user_prompt)
    SELECT NEW.id, NEW.name, NEW.system_prompt, NEW.user_prompt WHERE NEW.deleted = 0;
END;

CREATE TRIGGER prompt_studio_prompts_fts_delete
AFTER DELETE ON prompt_studio_prompts WHEN OLD.deleted = 0
BEGIN
    INSERT INTO prompt_studio_prompts_fts(prompt_studio_prompts_fts, rowid, name, system_prompt, user_prompt)
    VALUES ('delete', OLD.id, OLD.name, OLD.system_prompt, OLD.user_prompt);
END;

DROP TRIGGER IF EXISTS prompt_studio_test_cases_fts_insert;
DROP TRIGGER IF EXISTS prompt_studio_test_cases_fts_update;
DROP TRIGGER IF EXISTS prompt_studio_test_cases_fts_delete;
DROP TABLE IF EXISTS prompt_studio_test_cases_fts;

CREATE VIEW IF NOT EXISTS prompt_studio_test_cases_fts_content AS
SELECT id, name, description, tags
FROM prompt_studio_test_cases
WHERE deleted = 0;

CREATE VIRTUAL TABLE prompt_studio_test_cases_fts USING fts5(
    name,
    description,
    tags,
    content=prompt_studio_test_cases_fts_content,
    content_rowid=id
);
INSERT INTO prompt_studio_test_cases_fts(prompt_studio_test_cases_fts) VALUES ('rebuild');

CREATE TRIGGER prompt_studio_test_cases_fts_insert
AFTER INSERT ON prompt_studio_test_cases WHEN NEW.deleted = 0
BEGIN
    INSERT INTO prompt_studio_test_cases_fts(rowid, name, description, tags)
    VALUES (NEW.id, NEW.name, NEW.description, NEW.tags);
END;

CREATE TRIGGER prompt_studio_test_cases_fts_update
AFTER UPDATE OF id, name, description, tags, deleted ON prompt_studio_test_cases
BEGIN
    INSERT INTO prompt_studio_test_cases_fts(prompt_studio_test_cases_fts, rowid, name, description, tags)
    SELECT 'delete', OLD.id, OLD.name, OLD.description, OLD.tags WHERE OLD.deleted = 0;
    INSERT INTO prompt_studio_test_cases_fts(rowid, name, description, tags)
    SELECT NEW.id, NEW.name, NEW.description, NEW.tags WHERE NEW.deleted = 0;
END;

CREATE TRIGGER prompt_studio_test_cases_fts_delete
AFTER DELETE ON prompt_studio_test_cases WHEN OLD.deleted = 0
BEGIN
    INSERT INTO prompt_studio_test_cases_fts(prompt_studio_test_cases_fts, rowid, name, description, tags)
    VALUES ('delete', OLD.id, OLD.name, OLD.description, OLD.tags);
END;
