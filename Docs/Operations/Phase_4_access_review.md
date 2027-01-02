# Phase 4 storage isolation review

TASK-17965 follows the [Phase 3 register](phase3_table_review.csv) at `db4e16e5816`. The [Phase 4 register](phase4_table_review.csv) covers the 217 open names and 58 names declared in SQLite modules. These are logical table names. Several share a file and some occur in more than one schema.

| Starting group | Forced PostgreSQL policies | Application owner checks | Further verification |
| --- | ---: | ---: | ---: |
| 217 open names | 15 | 7 | 195 |
| 58 SQLite declarations | 0 | 1 | 57 |
| Total | 15 | 8 | 252 |

The [inventory test](../../tldw_Server_API/tests/CI/test_phase4_access_review.py) checks membership against the historical register. Paths in the CSV start under `tldw_Server_API/app`. Declaration references come from Phase 3. Read, insert and mutation columns sample SQL literals in the referenced modules, with the enclosing function and fields found in a WHERE clause or insert list. Of 275 names, 273 had a sample. The personalization purge constructs SQL dynamically for `episodic_memories`. The sampled modules yielded only a declaration for `media_collection_runs`. Blank cells indicate no matching sample for that operation. A matching field may belong to a join or a subquery. Neither a match nor its absence proves authorization.

## Changed boundaries

* [Provider credentials](../../tldw_Server_API/app/core/DB_Management/provider_credential_policies.py) require a transaction-local scope on the same connection as each PostgreSQL operation. The user and organization stores and OAuth state are in the register. Provider overrides and validation runs are two additional service tables outside it. Owner bootstrap checks policy names and enforcement flags on all five. Restricted runtime admission for user secrets also checks the exact PostgreSQL rendering of both policy clauses. Revalidate this rendering when changing PostgreSQL versions. Review same-name policy changes on the other four during migration. OAuth callbacks use the provider and a digest of the state. Expiry cleanup may read and remove expired or consumed records. Shared credential inventory has a separate read-only scope for the existing administrative listing. Organization deletion binds the organization and each locked child team. These scopes depend on a trusted backend selecting the authorized identity. Membership checks and inventory caller authorization remain essential.
* [Media](../../tldw_Server_API/app/core/DB_Management/media_db/schema/features/postgres_rls.py) applies existing parent visibility to eight derivative tables, including transcripts and chunks. Document annotations, progress and parsed references also require the active user. Audio presets remain personal. A shared parent does not expose a reader's progress. Application permission checks still control which members may modify shared content.
* [Sandbox persistence](../../tldw_Server_API/app/core/Sandbox/store.py) rejects owner changes on run, session, control session, volume and queue retries. Volumes retain their workspace. Queue insertion checks an existing run, while the service still permits a queue entry before a run exists. PostgreSQL dequeue accepts mapping rows.
* [Connector writes](../../tldw_Server_API/app/core/DB_Management/Connectors_DB.py) check owner on token update and owner plus provider on authenticated source creation. The legacy account-only service path remains available to internal callers. Never use it with request-supplied account IDs.
* [Permission revocation](../../tldw_Server_API/app/core/DB_Management/ACP_Sessions_DB.py) requires the owner in the SQLite delete. The service and database methods now require a keyword-only `user_id`. A stale lookup cannot remove another account's decision.

## Remaining review

The RLS guard went from 293 to 278 baseline names. They include the 252 follow-ups, eight application checks, and 18 prior dispositions (15 migration names, one service lease and two existing policies). The guard separately reports 28 dynamically constructed declarations. No new exemption was added. A baseline entry is a review prompt, not proof that a deployed table is exposed.

1. Exercise managed secret references, MCP credential bindings and slots, and external OAuth state with distinct account and workspace identities. Verify inventory callers and revocation after membership changes.
2. Test worker resume, deletion and scheduled dispatch with separate tenants, including schedules selected by ID and jobs queued before a run exists. Reconcile historical owner mismatches before replay.
3. Verify user database selection in SQLite paths, especially background jobs. Confirm the intended audience of shared feedback, monitoring alerts and audit exports before narrowing service-wide access.
4. Exercise shared email, data tables, claims review, evaluation, collection and sync paths using real deployment roles. Map dynamic declarations and duplicate table names to the live schema before applying new policies.

## Rollout and verification

1. Back up both database families. Drain old workers and pause traffic before migration. Old code does not set the new credential scope.
2. Run these four commands from the repository root with the deployment's real environment, but with the PostgreSQL schema owner as the login. `DATABASE_URL` carries the login for the first two commands, and the PostgreSQL content settings (`TLDW_CONTENT_PG_*`, `TLDW_PG_*` or `config.txt`) for the last two. The owner must be `NOSUPERUSER NOBYPASSRLS`, or the third command ends with an error. First confirm that the content settings select PostgreSQL, because with SQLite the last two commands succeed without touching the server. In single-user mode also set `TLDW_USER_DB_BACKEND=postgresql`, or the first command sets up the SQLite accounts file and succeeds without touching the server. Run all four, and continue only when each one exits without an error and the first logs no warning about missing tables.

   ```bash
   # Accounts and provider credentials (accounts database)
   python -m tldw_Server_API.app.core.AuthNZ.initialize --non-interactive
   # Chats, notes and Prompt Studio (content database, see below)
   python -m Helper_Scripts.DB-Related.pg_apply_rls_policies --apply
   # Shared media (content database)
   python -m tldw_Server_API.app.core.DB_Management.content_migrate
   # Collections (content database)
   python -c "from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase; CollectionsDatabase.for_user(1).close()"
   ```

   - Options in `DATABASE_URL` must be ones that both PostgreSQL drivers accept: `options=-c%20timezone%3DUTC`, for example, not `timezone=UTC`. Otherwise the first command stops because it can't get a connection.
   - If accounts and content use separate databases, set `DATABASE_URL` to the content database for the second command only. That command does not read `TLDW_CONTENT_PG_*` or `config.txt`. With the accounts address it would change the accounts database and still report success.
   - Grant the serving role its usual access to tables these commands create, for example `byok_validation_runs`, unless default privileges already do. The [migration guide](../Deployment/Postgres_Migration_Guide.md#chachanotes-schema-upgrade-with-a-separate-runtime-role) lists the grants for chats.
   - The schedulers are not part of these commands. They create and update their tables each time they connect, so the restricted serving role is refused. This also applies to workflow schedules when only `DATABASE_URL` is set and points to PostgreSQL. Use a separate role that owns nothing but a scheduler database (`WORKFLOWS_SCHEDULER_DATABASE_URL`, `SCHEDULER_DATABASE_URL`), keep workflow schedules in SQLite (`WORKFLOWS_SCHEDULER_SQLITE_PATH`), or turn them off (`WORKFLOWS_SCHEDULER_ENABLED=false`). Existing schedules are not moved to a new place. Copy or recreate them, or they stop without an error.
   - Known limit: some features create their tables on first use, and PostgreSQL refuses that for the restricted role even when the tables already exist. With this role they fail, or skip that part of their work: SSO account links (also used to take back a locked account), backup schedules, maintenance rotation runs, adding videos that check for an earlier copy, privilege trends, VN policy profiles and resource policy edits. The same goes for Watchlists, Evaluations and RAG feedback analytics when content is in PostgreSQL. Connectors and audio quota tiers fail only until an owner has created their tables. If you need one of these, wait for TASK-18285 before you switch to the restricted role.
   - Jobs in PostgreSQL also create their tables at every start. Give `JOBS_DB_URL` a separate role that owns only the Jobs tables, or set `JOBS_PG_SKIP_SCHEMA_INIT=true` once they exist.
   - If the first command stops with "Failed to ensure Postgres MCP Hub tables", an old installation may still have an index that MCP Hub no longer uses. While no server is running, let the owner run `DROP INDEX public.uq_mcp_credential_bindings_target_server;` in `psql`, then run the command again. It creates the replacement index. Dropping the old one first is safe, because its rule is stricter than the new one, so existing rows cannot conflict.
   - The schema owner must own every existing table. If the serving role once created tables itself, transfer them first, for example with `REASSIGN OWNED BY <serving role> TO <owner role>` as an administrator. Otherwise the commands stop with "must be owner".
   - If you come from an older release, also follow the "Before upgrading" notes in the [changelog](../../CHANGELOG.md), for example the one for the Workflows database.

   Verify enabled and forced policies on the five provider and twelve content tables before resuming traffic. Review existing policy expressions and stop on unexpected policy definitions.
3. Start the updated API and workers with a restricted serving role without superuser or RLS bypass privileges. Verify private and shared media with two accounts, OAuth refresh, organization removal and a sandbox retry on staging. Do not put administrative connection strings in the application environment.
4. Run `python Helper_Scripts/ci/rls_coverage_ratchet.py` and the focused tests recorded in TASK-17965. The focused checks cover provider repositories, restricted PostgreSQL startup, shared media, connector writes, sandbox retries, permission revocation and both review registers. The repository tests use temporary databases. They do not inspect deployment privileges or repair old rows.

No new ADR is required. These changes enforce existing ownership rules, including [ADR-047](../ADR/047-per-user-audio-preset-ownership.md).
