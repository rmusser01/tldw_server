-- Exact relevant table DDL extracted from a store constructed by published PR3226 source
-- 393c64159c5683889e5d2f29486aa8221269620f (SQLite79), module SHA256 65c25f4fab02e0068512c5b8ee91d97ceb3b251954ebae530428fa90cfe51cd8.
-- This is a catalog subset for constructor-admission regression coverage, not a full
-- historical store or a latest schema with a lowered marker. Full-store qualification
-- is recorded separately in Structured_Notes_PR3226_Dec10_Integration.md (receipts004/007).

CREATE TABLE db_schema_version(
  schema_name TEXT PRIMARY KEY NOT NULL,
  version     INTEGER NOT NULL
);

CREATE TABLE notes(
  id            TEXT PRIMARY KEY,                     /* UUID */
  title         TEXT NOT NULL,
  content       TEXT NOT NULL,
  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  deleted       BOOLEAN  NOT NULL DEFAULT 0,
  client_id     TEXT     NOT NULL DEFAULT 'unknown',
  version       INTEGER  NOT NULL DEFAULT 1
, conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL, message_id TEXT REFERENCES messages(id) ON DELETE SET NULL, content_language TEXT);

CREATE TABLE native_chat_quota_intents (
            client_id TEXT NOT NULL,
            candidate_id TEXT NOT NULL,
            intent_kind TEXT NOT NULL CHECK (intent_kind IN ('reserve', 'release')),
            owner_key TEXT NOT NULL,
            size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
            state TEXT NOT NULL CHECK (state IN ('pending', 'confirmed')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (client_id, candidate_id, intent_kind),
            FOREIGN KEY (client_id, candidate_id)
                REFERENCES native_chat_asset_candidates(client_id, candidate_id)
        );

INSERT INTO db_schema_version(schema_name, version) VALUES ('rag_char_chat_schema', 79);
