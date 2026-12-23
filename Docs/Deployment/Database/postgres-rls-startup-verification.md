# PostgreSQL Startup Row-Level Security (RLS) Verification Release Note

## What Changed

In PostgreSQL content mode, hardened deployments run the application server as a non-owner database role (`NOSUPERUSER NOBYPASSRLS`) so `FORCE ROW LEVEL SECURITY` binds application queries. Previously, when startup fell back to read-only verification (`_assert_pg_rls_policies_present`), it checked only 7 core ChaCha tables (`notes`, `character_cards`, `conversations`, `messages`, `chacha_keywords`, `keyword_collections`, `sync_log`).

Startup verification now derives its table and policy inventory directly from `build_chacha_rls_sql()`, covering the **full ChaCha tenant-isolated table set**—including all Study, Flashcards, Study Packs, Source Review, Study Suggestions, Workspace, Notes, Dictionary, and Chat tables (`decks`, `flashcards`, `flashcard_reviews`, `flashcard_review_sessions`, `flashcard_assets`, `flashcard_templates`, `deck_shares`, `study_packs`, `study_pack_job_receipts`, `study_pack_cards`, `flashcard_citations`, `flashcard_keywords`, `source_review_plans`, `source_review_occurrences`, `suggestion_snapshots`, `suggestion_generation_links`, and any Media-owned `claims_*` tables present in the schema).

Additionally:

- `flashcard_templates` name uniqueness on PostgreSQL is now scoped per owner: `(client_id, name) WHERE deleted = FALSE` (migrated idempotently in-place while preserving existing rows).
- `flashcard_keywords` (parent-scoped to `flashcards` and `chacha_keywords`), `suggestion_snapshots`, and `suggestion_generation_links` now enforce `ENABLE ROW LEVEL SECURITY`, `FORCE ROW LEVEL SECURITY`, and tenant isolation policies (`USING` + `WITH CHECK`).

## Action Required for Operators Before Upgrading

If your PostgreSQL deployment runs the application server as a **non-owner role**, run the schema migrations and RLS policy installer as the **table owner** before restarting the application server:

```bash
# Run as the PostgreSQL table owner role
PYTHONPATH=. python Helper_Scripts/DB-Related/pg_apply_rls_policies.py --apply
```

If any required table is missing `ENABLE ROW LEVEL SECURITY`, `FORCE ROW LEVEL SECURITY`, or its expected tenant policy, the server will refuse to start and log the exact list of unprotected tables so you can apply the owner migration safely.

## Verification

- Non-owner startup probe coverage: `tldw_Server_API/tests/Services/test_startup_pg_rls_mandatory.py`
- Live PostgreSQL `NOSUPERUSER NOBYPASSRLS` study isolation (`USING` + `WITH CHECK`), template uniqueness, and suggestion/keyword RLS coverage: `tldw_Server_API/tests/DB_Management/test_chacha_study_tables_rls.py`
- Static RLS coverage ratchet: `tldw_Server_API/tests/CI/test_rls_coverage_ratchet.py`
