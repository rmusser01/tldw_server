"""Portable durable candidates for owner-scoped claim vector reconciliation."""

CLAIM_VECTOR_WORK_DDL = (
    """CREATE TABLE IF NOT EXISTS claim_vector_work (
        owner_user_id TEXT NOT NULL, claim_uuid TEXT NOT NULL, media_id BIGINT NOT NULL,
        chunk_index INTEGER NOT NULL, revision BIGINT NOT NULL, vector_id TEXT NOT NULL,
        PRIMARY KEY (owner_user_id, claim_uuid, vector_id)
    )""",
    """CREATE INDEX IF NOT EXISTS idx_claim_vector_work_chunk
       ON claim_vector_work (owner_user_id, media_id, chunk_index, vector_id)""",
)
