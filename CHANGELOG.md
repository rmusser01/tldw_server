# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to Some kind of Versioning

## [Unreleased]

### Added

- **Lock your own account (multi-user mode, server side).** `POST /api/v1/auth/account/lock` signs every session out and refuses every token of the account with 423 `account_locked` until the link mailed to the account's address is followed (`POST /api/v1/auth/magic-link/verify`); `GET /api/v1/auth/account/lock-availability` says whether locking is possible (it needs `EMAIL_PROVIDER=smtp`, `PUBLIC_WEB_BASE_URL` and a verified email). API keys of a locked account stop working and keys created in the week before the lock stay suspended after the unlock; `POST /api/v1/users/api-keys/{key_id}/unsuspend` restores one and API-key metadata gains `suspended_at`. For 7 days after an email change, the lock mail also goes to the previous address and that link takes the account back. An administrator unlocks with `POST /api/v1/admin/users/{user_id}/security-unlock`; admin user listings gain `security_locked_at`. Slack, Discord, ACP trigger and Telegram requests of a locked owner are refused. The AuthNZ database gains `users.security_locked_at`, `users.credentials_valid_after` and `api_keys.suspended_at` (SQLite migration 109; PostgreSQL adds them at startup). ADR-104, TASK-15679. **Before upgrading:** on PostgreSQL where the schema owner migrates the schema and the API runs as another role, the API refuses to start with `AUTHNZ_CORE_SCHEMA_NOT_READY` until the two `users` columns exist, and API-key requests fail until `api_keys.suspended_at` exists. Run the owner migration (`python -m tldw_Server_API.app.core.AuthNZ.initialize` as the owner role) or add them by hand: `ALTER TABLE public.users ADD COLUMN IF NOT EXISTS security_locked_at TIMESTAMPTZ`, `ALTER TABLE public.users ADD COLUMN IF NOT EXISTS credentials_valid_after TIMESTAMPTZ` and `ALTER TABLE public.api_keys ADD COLUMN IF NOT EXISTS suspended_at TIMESTAMPTZ`.
- **An account take-back undoes what may have been set up to act later (multi-user mode).** The link to the previous address now also pauses the account's workflow schedules, scheduled tasks and agent triggers, cancels its active workflow runs, removes Telegram links bound since its window opened, drops its pending webhook retries and fails its open meetings dispatches (`queued`, `retrying` and `processing`), revokes the share links and prototype collaborators made in the window and the workspace shares made or changed in it, and tells the owner in an inbox notification what it did; share links to single chat conversations are not revoked (the notification says so); a plain unlock does none of this. Public share links and prototype collaborator tokens of a locked or deactivated owner are refused. Rolling back: a server from before this change answers 500 on `GET /notifications` for a user who holds a notice of the new kind `account_taken_back` (ADR-104, TASK-15683).
- **Account lock in the WebUI (multi-user mode).** The Active sessions page locks the account (where the server can mail the unlock link, otherwise it says why), lists API keys the lock suspended with Restore, and right after an unlock says what happened. Sign-in and unlock links open `/auth/magic-link`, which says which address the link is for and signs in when the button is pressed; `/auth/reset-password` sets a new password from the reset mail and the sign-in page has Forgot password. A locked account's browsers are signed out with a notice and Send me a new link. Server Admin shows locked accounts and unlocks them. `/auth/*` pages send `Referrer-Policy: no-referrer`, and browser Sentry events drop `token=` values in the webpack builds that load Sentry (ADR-104, TASK-15698).
- **Two-factor authentication on emailed links (multi-user mode).** An account with two-factor authentication gives its authenticator code or a backup code at `POST /api/v1/auth/magic-link/verify` (`mfa_token`; 401 `mfa_required` or `mfa_invalid` leaves the link unused), for sign-in and for the unlock link, and the WebUI's link page asks for it. A take-back link asks for no code and turns two-factor authentication off, because the authenticator may not be the owner's. A backup code from the mail sent at enrolment also passes the step, so a mailbox that still holds that mail is enough on its own (a recorded limit, ADR-104). `python -m tldw_Server_API.app.core.AuthNZ.reset_admin_password --disable-mfa` turns it off from the console for a lost authenticator (ADR-104, TASK-15680).
- **New settings size the one background thread that runs embeddings for synchronous callers:** `EMBEDDINGS_SYNC_BRIDGE_TIMEOUT_SECONDS` (300), `EMBEDDINGS_SYNC_BRIDGE_WORKERS` (4) and `EMBEDDINGS_SYNC_BRIDGE_MAX_INFLIGHT` (8), or `[Embeddings] sync_bridge_*` in config.txt. Per-user token budgets do not apply to these embeddings, as before; the calling route's request limits do (TASK-13950.222).
- **The admin UI shows locked accounts and unlocks them.** The users list of `admin-ui` marks a security-locked account "Locked" and offers "Unlock account", which asks for an audit reason and reauthentication (TASK-15699).

### Changed

- **Upgrading a PostgreSQL deployment with a separate serving role needs four commands by the database owner.** Back up both database families and stop the old servers and workers. Then run the owner commands for accounts and provider keys, chats and notes, shared media, and Collections, as listed in [Rollout and verification](Docs/Operations/Phase_4_access_review.md#rollout-and-verification). `AuthNZ.initialize` is only the first of them. If a command is skipped, a server with the restricted role may refuse to start, or start with failing features and with stored organization keys not yet protected by row security. Start the updated servers and workers together, because older ones do not set the new access scope (TASK-16954).
- The WebUI's LLM Provider Keys page no longer offers Voyage when you add a key. A Voyage key you already stored is still listed and can be deleted, and the server still accepts one (TASK-13950.228).
- **Embeddings refuse an admin-disabled provider or a denied model on every route, not only `POST /embeddings`.** On the server's credential, a provider the admin override disables, a model on its `denied_models` or a model off its `allowed_models` is refused by `POST /api/v1/embeddings/collections`, model warmup and download, `POST /api/v1/media/{media_id}/embeddings`, the media embeddings batch and search routes and media reprocess, with 403 and the same `{"error_code", "message"}` detail as `POST /embeddings`; they used to run the model. Queued embeddings jobs fail without retry with `<code>: <message>`, also when the refused model is the HuggingFace fallback; media add marks the item's embeddings failed with the code; an embeddings A/B run fails with the code and is not retried. The vector stores, RAG, evaluations and other direct engine callers follow with TASK-13950.222 (TASK-13950.221).
- **Notes semantic indexing refuses an admin-disabled provider or a denied model on any key**, and a model off `allowed_models` unless the key is the user's own. The generation fails with `notes_semantic_embedding_system_failure`, and the server log names the policy code (TASK-13950.221).
- **Vector stores, the workflow `embed` step, the RAG diversity metric and transcript tree segmentation embed through the shared embeddings runtime.** An admin-disabled provider or a denied model now refuses them with 403, the runtime cache and circuit breaker apply, and batches of 100 are used. `/vector_stores` upserts, queries and create-from-media with an unimplemented default provider answer 400 instead of 500. When no model is given, these callers use the configured `[Embeddings] embedding_provider` with its model. `local_api` and `openai` embeddings in these callers keep using `[Embeddings] embedding_api_url` / `embedding_api_key` (TASK-13950.222, TASK-13950.221).
- **RAG search and evaluations now embed through the shared embeddings runtime, so admin policy applies to them.** An admin-disabled embedding provider or a denied model (or one off `allowed_models` on the server's key; a user's own key may still run it) is refused instead of run. Media DB search answers 403 with the POST /embeddings error, and the stream ends with the same code. HyDE, batch clustering and multi-vector passages skip themselves; HyDE and multi-vector record the code, and batch clustering logs the refusal. An unreadable override store answers 503, and an unknown or unimplemented provider or a bad embedding configuration answers 400. `/rag/batch` fails as a whole on a refusal. An evaluation fails with `<code>: <message>` on a refusal, or when its index cannot be embedded, instead of scoring samples against the wrong corpus. A dataset without a corpus is still skipped. A Data Tables generation, a Recurring Question run or an Embeddings A/B test run fails with the code instead of retrying (an unreadable override store, 503 `credential_store_unavailable`, is still retried), a workflow `rag_search` step returns it as `metadata.error`, and the MCP media search and slides-from-RAG tools answer it as an authorization error. A scoped Media DB search still embeds only with a model in the server's embedding model map: the `[Embeddings]` model or one of the built-in Hugging Face models. Multi-vector passages use the `[Embeddings]` default model, like the other RAG stages (TASK-13950.222, TASK-13950.221).
- **Those embeddings routes answer 503 `credential_store_unavailable` when the provider-override store cannot be read**, as `POST /embeddings` does; a queued job is retried (TASK-13950.221).
- **The embeddings workers load the provider-override store before they take work**: the embeddings `jobs_worker`, and the Redis worker's `embedding`, `content` and `all` stages. A worker whose store cannot be read, or whose SQLite `users.db` is not at its `DATABASE_URL`, does not start (TASK-13950.221). **Before upgrading:** give these workers the API's `AUTH_MODE` and `DATABASE_URL` (on SQLite they must reach the API's `users.db`, or they enforce another store's denials), and its real `SINGLE_USER_API_KEY` (single-user) or `JWT_SECRET_KEY` (multi-user): AuthNZ settings refuse to load without it, the `change-me` placeholder included, and the worker then stops with a message naming these settings. `Dockerfiles/docker-compose.embeddings.yml` does this for its workers: pass it after the API's file (`docker-compose.yml`, `docker-compose.single-user.yml`, `docker-compose.host-storage.yml` or `docker-compose.multi-user-postgres.yml`) and rebuild the API image; it no longer runs alone, so commands for its monitoring services need the API's file too. The workers take the API's data mounts, Redis, `AUTH_MODE`, databases and keys; `AUTH_MODE`, `DATABASE_URL` and `JOBS_DB_URL` in the shell no longer reach them directly. With `docker-compose.yml` it also gives the API that Redis. In multi-user mode set `BYOK_ENCRYPTION_KEY`, or the workers cannot decrypt stored provider keys. An API run on the host needs its workers on the host too (TASK-18653).
- **Kanban vector and hybrid search now return the embeddings refusal instead of silently returning keyword results:** 403 for an admin-disabled provider or a denied model, 503 `credential_store_unavailable` when the override store cannot be read, 400 when the runtime refuses the request; a model the server has not configured still falls back to keyword search. `search_mode=fts` is unchanged, and a provider outage or timeout still falls back to keyword search. The WebUI's Kanban card search filters on the client and never calls this route, so the WebUI is unaffected (TASK-13950.221).
- **Embeddings made by synchronous features now run through the shared embeddings runtime, so admin provider and model denials, the shared cache and the circuit breaker apply to them:** ChromaDB vector search, character exemplars and chat persona guidance, claim vectors, MediaWiki imports, retrieval-tuning recipes, agentic RAG paragraph scoring, the RAG evaluator's answer similarity, the Workflows semantic cache and the transcript segmenter. A denial is no longer silently skipped. Claim vectors stay pending, log the code and are retried. MediaWiki items carry `Embedding refused: <code>`. Retrieval-tuning runs fail with the code; a store outage or a server shutdown is retried. The semantic cache step reports `embedding_refused`, and optional stages record the code. A MediaWiki request key still pays for its import and bypasses the shared cache, and it is held to the provider's `allowed_models`. Like every raw key, only a user's own stored key, through the credential runtime, may run a model off that list. The RAG evaluator embeds only with a model configured in `[Embeddings]`, so it never spends the server's OpenAI key on an unconfigured default (TASK-13950.222, TASK-13950.221).
- **Background work of a security-locked or deactivated account is paused (multi-user mode).** Its queued jobs are not claimed and keep their retry count; its scheduled workflow, watchlist and ACP fires, scheduled-task automations, companion reflections and claims review metrics are skipped and not caught up; its queued Scheduler tasks complete as skipped with reason `owner_blocked`, and a skipped watchlist enrichment, briefing delivery or audio briefing is recorded as failed with code `owner_blocked`; its workflow and meetings webhook retries wait without spending an attempt. The pause is lifted in each process within 30 seconds plus one read of the unlock or reactivation; queued jobs then start at the worker's next poll (a worker that has been polling empty backs off up to 30 seconds), and workflow and meetings webhook retries at their dead-letter loop's next pass (every 15 seconds by default). A running workflow run of such an account is cancelled with `status_reason` `owner_blocked` at its next start, resume or step attempt, and is not resumed. Jobs of the administrator domains `admin_backups`, `maintenance`, `byok` and `privilege_maps` are not paused. Deactivating a user therefore now also stops their background work. Every cancelled workflow run, also one a user cancelled, now starts no further step, keeps its status and reason instead of ending `failed` with `invariant_violation` when its last step finishes, and leaves no step run `running`; a user's cancel sends the `cancelled` completion webhook the same way whether the run was started or resumed, and no completion webhook is sent for a run cancelled because its owner is blocked or for any run that ends while its owner is blocked, whatever its status; it is not sent after the unlock (ADR-104, TASK-15851).
- **An inactive user's API key now answers 401 "Invalid API key" instead of 400 "Inactive user"**, and `PUT /api/v1/admin/users/{id}` no longer accepts `is_locked` (it wrote a column that does not exist and returned 500). Changing an administrator's own email through that route needs the step-up check. A self-service email change to an address another account released in the last 7 days is refused with `email_recently_released` (TASK-15679).
- **Changing your own email address needs your current password (multi-user mode).** `PUT /api/v1/users/me`, `PATCH /api/v1/users/me/profile` and `PATCH /api/v2/users/me/profile` refuse a change of your own email address without the correct `current_password` in the same request, with 403 and `current_password_required`, `current_password_invalid`, or `email_change_requires_admin` (an account without a password, such as an SSO-only one, whose address an administrator changes). The previous address is kept (`users.previous_email` and `users.email_changed_at`; SQLite migration 108, PostgreSQL adds the columns at startup) and gets a notice once the change commits; within 7 days of a change, a further change keeps the original previous address. Single-user mode needs no password. Admin changes of another user's email are unchanged. A chatbook full-account restore no longer changes the account's email address (TASK-15640).
- **`allowed_models` now governs only the server's key; `denied_models` is the explicit model disallow.** A model off a provider override's `allowed_models` is refused on the server's key, an org or team key, and a user key sent to an operator's endpoint, and it runs on a user's own key at the provider's vendor, as a provider the server has no key for does. A model on the new `denied_models` is refused on every key and path (`model_denied`, 403) and wins when a model is on both lists. This narrows the `allowed_models` part of the bullet below. The admin API (`PUT /api/v1/admin/llm/providers/overrides/{provider}`) and the admin UI's provider override dialog set it, and `GET /api/v1/llm/providers` hides denied models. The AuthNZ database gains `llm_provider_overrides.denied_models` (SQLite migration 107; PostgreSQL adds it at startup) (TASK-15582). **Before upgrading:** an existing `allowed_models` now lets users run off-list models on their own keys. An admin who meant those models to be forbidden must add them to `denied_models`. On PostgreSQL, start the API once before standalone workers and the `tldw-evals` LLM commands: its start-up adds the column, and until then they cannot load the overrides and refuse every LLM call. Four paths still check `allowed_models` on every key, the user's own included, because they check before the call's key is known: shared-workspace chat, the persona voice preflight, embeddings, and text-to-speech (`/audio/speech` and streaming).
- **An admin-disabled provider or model is refused on every key and path.** A provider the admin provider override turns off, or a model off its `allowed_models` (each OpenRouter fallback model included), is refused for every LLM call: on the user's own key, a team or org key and the server's, in chat and in every server-side feature. This reverses the server-key fallback of #3523 (TASK-15581). **Before upgrading:** an existing disable or allowlist now also stops server-side features (RAG generation, claims, workflows, evaluation judges, summarization) configured with that provider or another model. Standalone workers and the `tldw-evals` LLM commands load the overrides from the AuthNZ database at start, so they need the API process's `DATABASE_URL`.
- **`POST /api/v1/embeddings` always runs the request orchestrator; `EMBEDDINGS_ORCHESTRATOR_ENABLED` is ignored.** The legacy request flow is removed (TASK-13950.223). **Before upgrading:** on a deployment that did not set the flag, some error answers change: a provider's upstream 5xx answers 503 instead of 500, with the same detail (for example `Google embeddings error`); the generic 503 `Embedding service error` becomes 503 `Embedding provider execution failed` or `Embedding provider unavailable`; a malformed provider reply answers 502 `Embedding provider returned invalid embedding vectors` or `Invalid Hugging Face embeddings response format` instead of 503 `Embedding service error` (for a malformed Hugging Face reply the two 502 texts trade places). Two metrics change: `embedding_provider_failures_total` no longer uses the `exception` reason (every failure is labelled `http_<status>`), and `embedding_token_inputs_total` counts a token-array request after the provider and model policy accept it, so a refused request is no longer counted; a provider's non-retryable 4xx reply and a reply with the wrong number of vectors are no longer counted in `embedding_provider_failures_total` (legacy counted them as `http_<status>`; a follow-up restores it), and a failed fallback is labelled with the model it was mapped to, not the requested one.
- **Turning two-factor authentication on needs your current password (multi-user mode).** `POST /api/v1/auth/mfa/verify` takes `current_password` and answers 403 `current_password_required` or `current_password_invalid` without the right one; API clients that enrol MFA must send it. An account that signs in only by emailed link or SSO sets a password through forgot-password first (TASK-15680).
- **The background pause reaches more work of a locked or deactivated account.** A WebSub hub's push is answered 503 with `Retry-After` and not stored, WebSub subscriptions are not renewed until the unlock, and claims-alert evaluation and email are skipped. A skipped audio briefing shows as failed with reason `owner_blocked` on its run, and a skipped scheduled-task automation leaves a run of status `skipped`. Reads of the blocked accounts no longer run on the caller's thread (TASK-15852).
- **Session and API-key times end in `Z`.** `GET /api/v1/auth/sessions`, `/users/sessions`, `/users/api-keys`, the admin routes that share their schemas and the admin key audit log send UTC times with a zone designator; before, they were sent without one and had to be read as UTC (TASK-15700).
- **`mlx` is served on `POST /api/v1/embeddings` and `/api/v1/embeddings/batch`.** The request was refused with 400 "Provider 'mlx' not implemented" although the other embeddings paths served it; it now runs on the MLX adapter (200, or the adapter's mapped 400/429/502/503) (TASK-13950.228).

### Security

- **The compose files publish PostgreSQL and Redis on 127.0.0.1 only.** `Dockerfiles/docker-compose.yml` and `docker-compose.host-storage.yml` published Redis (6379), which has no password, and PostgreSQL (5432), whose fallback password is public, on every network interface; `docker-compose.postgres.yml` and `docker-compose.pg.yml` did the same with PostgreSQL and PgBouncer (6432). The API, the workers and programs on the Docker host connect as before. **Before upgrading:** if you connect to one of these ports from another machine, use an SSH tunnel (`ssh -N -L 5432:127.0.0.1:5432 you@docker-host`), or, for PostgreSQL with your own password, publish the port on a private address in a compose file of your own; [Database ports](Dockerfiles/README.md#database-ports) shows both. On Linux, also upgrade Docker Engine to 28.0.0 or later: older versions still let hosts on the same network segment reach ports published on 127.0.0.1. On Linux this also applies to containers of other projects that connect through the host's address. A compose file of yours that repeats `5432:5432` or `6379:6379` without an address now clashes with the 127.0.0.1 one: remove the line or name an address. If a port was reachable from an untrusted network, change the PostgreSQL password (TASK-18673).
- **The PostgreSQL helper scripts publish on 127.0.0.1 only.** `Helper_Scripts/launch_postgres.sh` and `Helper_Scripts/Testing-related/start_postgres_for_tests.sh` published PostgreSQL, whose default password is public, on every network interface. The samples in the embeddings deployment, horizontal scaling, AuthNZ database and PostgreSQL setup guides did the same with PostgreSQL or a Redis without a password; the horizontal scaling guide now shows how to publish both on a private address with your own passwords. **Before upgrading:** a container that `launch_postgres.sh` created earlier keeps its old address, and the script now warns about it. Save the databases you need, run `docker rm -f tldw_postgres_dev` and start the script again. To connect from another machine, see [Database ports](Dockerfiles/README.md#database-ports) (TASK-18710).
- **The test suite's PostgreSQL container is published on loopback only, and the helper scripts no longer report ready too early.** The test fixture created `tldw_postgres_test`, whose password is public, on every network interface, and took Docker's open port for a ready server; it now waits until PostgreSQL answers. `launch_postgres.sh` and `start_postgres_for_tests.sh` reported ready while the image's temporary first-start server still ran, and the second did so even when the server never came up; both now wait for TCP connections and fail with an error after 60 attempts (TASK-18730). **For contributors:** an existing `tldw_postgres_test` keeps its old address; when no test run uses it, `docker rm -f tldw_postgres_test` deletes it with its databases, and the next run creates a new one.
- **The Google and Hugging Face embeddings adapters' synchronous path applies the egress policy.** It opened a raw HTTP client and posted to the configured base URL without the outbound host check that every other provider call makes; Notes semantic indexing reached it in a default install. It now posts through `http_client.fetch` (egress check and DNS pinning, one attempt, no redirects, as before) (TASK-13950.220). **Before upgrading:** where egress is restricted (`EGRESS_ALLOWLIST`, `EGRESS_DENYLIST`, or the strict egress profile, the default when `ENVIRONMENT` is `production`, which needs an allowlist match), Notes indexing to a Google or Hugging Face endpoint outside the policy now fails, as OpenAI's already did; add that host to the allowlist. A Google- or Hugging Face-compatible embeddings endpoint on a private or loopback address (a self-hosted server on the LAN or `localhost`) now needs `WORKFLOWS_EGRESS_BLOCK_PRIVATE=false` for Notes indexing and the other synchronous callers, and one on a port other than 80, 443 or 8080 needs that port in `WORKFLOWS_EGRESS_ALLOWED_PORTS`, as `POST /embeddings` already did.
- **Collections' export-cleanup, reading-import and removed-render ledgers are owner-only on PostgreSQL.** `file_artifact_export_cleanup`, `reading_import_receipts` and `removed_presentation_renders` had no row-level security, so only each query's `WHERE` clause kept one account out of another's rows. Each now forces RLS with an owner policy, and the export clean-up, export jobs, reading imports, outputs purge and presentation render worker run as each row's owner (TASK-16125). **Before upgrading:** in a split-role PostgreSQL deployment (separate owner and serving roles), run the Collections command from [Rollout and verification](Docs/Operations/Phase_4_access_review.md#rollout-and-verification) as the owner first. Until it has run, the serving role still starts, but every Collections request fails with HTTP 500 and Collections background jobs fail; the log shows the DatabaseError "Collections PostgreSQL collections_owner policies require owner migration". Stop API and worker processes still on the old version before the owner role migrates, because their background jobs do not run as the row owner and fail against the new policies.
- **Wrong passwords on the administrator step-up check now count toward the per-user limit on wrong current passwords.** After five wrong `admin_password` values on privileged admin actions in 15 minutes, these actions and change-password answer 429 with `Retry-After`, also for the right password, until 15 minutes after the fifth. The mailed step-up token still works. On PostgreSQL wrong passwords sent at the same moment can exceed five before the 429 (TASK-16022).

### Fixed

- **`Dockerfiles/docker-compose.embeddings.yml` starts without a GPU, scales, and no longer exposes Redis.** **GPU users:** the embedding workers no longer reserve an NVIDIA GPU by default; add `-f Dockerfiles/docker-compose.embeddings-gpu.yml` after the embeddings file, or they run on the CPU. The documented `--scale` commands work: the worker containers have no fixed names any more, so use `docker compose ... logs embedding-workers`, with the same `-f` files, instead of `docker logs tldw-embedding-workers`. The file no longer publishes Redis, which has no password, on port 6379, and Redis Commander, Grafana (admin/admin) and Prometheus listen on 127.0.0.1 only, so reach them from another machine through a tunnel or a proxy with a login; `docker-compose.yml` and `docker-compose.host-storage.yml` still publish 6379 themselves, on 127.0.0.1 only now (see Security). The embedding and content workers keep downloaded models in the checkout's `models/` directory instead of losing them with the container. Prometheus and Grafana mount files that exist, and Prometheus reaches the stack's API on Linux too: it reads `tldw_Server_API/Config_Files/prometheus.yml`, or your own file when `TLDW_PROMETHEUS_CONFIG` is set to its absolute path; set that if you created `Config_Files/prometheus.yml`. The sample RAG SLO alerts have the time range Grafana requires (TASK-18668).
- **The sample Grafana alert rules in `Docs/Deployment/Monitoring/Alerts` evaluate.** Grafana loaded all 13 but could not evaluate any, so each turned into a false alarm and none could report a problem in the app. They now fire on what their descriptions say; the rules that say "per minute" no longer compare a per-second rate. Copy the files again if you mounted your own copy. The MCP rules need a scrape job for `/api/v1/mcp/metrics/prometheus` (TASK-18691).
- **The shipped Prometheus configurations also scrape the MCP metrics.** No MCP alert rule had data, because `Dockerfiles/Monitoring/prometheus.yml` and `tldw_Server_API/Config_Files/prometheus.yml` left out `/api/v1/mcp/metrics/prometheus`. Besides the login, the new target needs `MCP_ALLOWED_IPS` with Prometheus's address in the API's environment, or it answers 403. Prometheus in `Dockerfiles/Monitoring` also starts again: it exited because `Docs/Operations/monitoring/alerts/embeddings_slos.yaml` was not valid YAML. The rules in `Helper_Scripts/Samples/Grafana/alerts`, which Grafana refused to load, are gone; the useful ones (RAG cache hit ratio, LLM cost rate, MCP connection errors) are now in `Docs/Deployment/Monitoring/Alerts` (TASK-18700).
- **The Compose files pass `MCP_ALLOWED_IPS` to the API.** `Dockerfiles/docker-compose.yml`, `docker-compose.single-user.yml` and `docker-compose.host-storage.yml` left it out, so allowing a Prometheus container to scrape the MCP metrics took an override file. Unset or empty, it stays `127.0.0.1,::1`. If your shell or env file already sets it, it now takes effect in these stacks. `Docs/Deployment/Monitoring/Metrics_Cheatsheet.md` shows how to give Prometheus a fixed address, and the MCP admin guide no longer scrapes a metrics port that does not exist (TASK-18712).
- **The PostgreSQL health checks wait for the real server.** On first start the postgres image runs a temporary server that only its Unix socket reaches, then restarts. The Compose files asked that socket, so services could start while the database was about to shut down; they now ask 127.0.0.1. An existing copy of `docker-compose.production.yml` still passes the preflight; to get the fix, add `PGHOST: 127.0.0.1` under `environment` of its `postgres` service just before your next deploy, not after one, because a rollback refuses a Compose file that changed since its deploy. Leave the health check command as it is: the preflight, also that of the older image a rollback starts, accepts only that command (TASK-18740).
- **The monitoring overlay `Dockerfiles/Monitoring/docker-compose.monitoring.yml` starts with its shipped configuration and scrapes the API.** With the command its header recommends, its mounts pointed at files that do not exist; started alone or by `make monitoring-up` it had no API to scrape; and either way Prometheus never got its API key, because Docker emptied the volume that held it before Prometheus started. The service that stages the key now keeps running, and `make monitoring-up` joins the API stack's network. **Before upgrading:** if you started it with `make monitoring-up`, run `docker compose -p monitoring down` first; Grafana then starts with a new volume, and the old one, `monitoring_grafana_data`, is kept. A relative `ALERTMANAGER_CONFIG` now starts from `Dockerfiles/`: write `../Docs/...` instead of `../../Docs/...` (TASK-18724).
- **Prometheus gets its API key in the production monitoring stack, `Dockerfiles/Monitoring/docker-compose.production.yml`.** Docker emptied the volume that held the key before Prometheus started, so no scrape could log in. The service that stages the key now keeps running, and `up` fails with the reason in its log when the key file is not accepted. If you copied the key rotation commands from `Docs/Deployment/Production_Reference_Deployment.md`, copy them again: the old ones wait forever (TASK-18745).
- **Windows server startup with workspace terminals.** Registering workspace routes no longer requires Unix-only PTY modules. Host terminals remain POSIX-only and report an unsupported-platform error on Windows, even when enabled (TASK-16146).
- **Admin configuration edits reject bare carriage returns.** Import and section update reject those values without changing the INI file or its rollback snapshot; normal multiline values still work (TASK-16182).
- **On PostgreSQL two administrators who change each other's role, reset each other's password, require MFA of each other or deactivate each other at the same moment no longer deadlock (one request answered 500)** (TASK-16076).
- **A Resource Governor `daily_cap` on `authnz.forgot_password` or `authnz.reset_password` is enforced on SQLite.** Both routes now reserve before their request transaction opens. A request whose body fails validation now counts against those limits (TASK-16127).
- **`DELETE /api/v1/admin/users/{user_id}/virtual-keys/{key_id}` revokes the key.** It answered 500 and left the key usable (TASK-16070).
- **On SQLite a single-user browser session's last activity is stored on each request, and a session token matched under its legacy hash is stored under the current one.** Both writes were rolled back (TASK-16072).
- **`POST /api/v1/embeddings` with `embedding_provider = local_api` uses `[Embeddings] embedding_api_url`** when no `LOCAL_API_URL` or BYOK endpoint is set, and sends `[Embeddings] embedding_api_key` with that URL when the caller gave neither a URL nor a key (TASK-13950.222).
- **Workflow webhook retries on a PostgreSQL content database.** The administrator's retry list and the retry worker's read both called a helper that did not exist and failed on every call, so a failed completion webhook was never retried there. Both now read the queue, and the worker retries a due delivery with its usual backoff. Deliveries that failed before this fix are still queued and go out on the worker's first passes, within their remaining attempts. A PostgreSQL connection that cannot be had for one pass no longer stops the worker (TASK-15683, TASK-15894, #3880). **Before upgrading:** the Workflows database moves to schema version 10, which adds the delivery's lease token; stop older delivery workers first, and on PostgreSQL initialize the Workflows schema as its owner before starting workers or a restricted serving role (see `Docs/Code_Documentation/Workflows_Module.md`).
- **A missing embeddings engine package no longer stops the app from importing**; embeddings report unavailable (503 on `/embeddings/health`) instead (TASK-13950.224).
- The embeddings request batcher's error logs name the exception type, not its text, which could carry request input or a key (TASK-13950.225).
- `GET /api/v1/admin/dependencies` no longer answers 500: its embeddings check imported a name that does not exist. It now reports what `/embeddings/health` reports, and a check that cannot import counts as one degraded dependency (TASK-13950.226).
- Embeddings recipe hints mark providers the embeddings runtime does not serve (jina, azure and others) as `disallowed_provider` instead of `ready` (TASK-13950.227).
- In multi-user mode with CSRF protection on (the default), `POST /api/v1/auth/magic-link/request`, `magic-link/verify`, `forgot-password` and `reset-password` were refused by the CSRF check (403) when the WebUI called them, so a mailed link could not be redeemed from the WebUI or from the Settings "Magic link token" field. They are now exempt, like login and refresh: they run before any session exists, read no cookie and act only on the token or address in their body (TASK-15698).
- `POST /api/v1/auth/reset-password` ends the user's sessions inside its own transaction on both backends; on SQLite the revoke used to wait on the request's own write lock, so a reset answered 500 or left every session valid. A sign-out that fails answers 500 and leaves the password and the token unchanged (TASK-15679, TASK-15682).
- `POST /api/v1/auth/forgot-password` keeps its generic 200 answer when the reset token cannot be stored (it answered 500, which told an existing account from an unknown address); the database error is logged (TASK-15679).
- **Password reset works on fresh installs.** Forgot-password could not store a token because the packaged SQLite schema created `password_reset_tokens` without `token_hash` and `ip_address` and PostgreSQL created no such table; SQLite migration 110 rebuilds it (its old rows could never be redeemed and are dropped) and PostgreSQL creates it at startup (TASK-15678). **Before upgrading:** on PostgreSQL where the schema owner migrates the schema and the API runs as another role, the API refuses to start with `AUTHNZ_CORE_SCHEMA_NOT_READY` until the table exists. Run the owner migration (`python -m tldw_Server_API.app.core.AuthNZ.initialize` as the owner role), or create it by hand: `CREATE TABLE IF NOT EXISTS public.password_reset_tokens (id SERIAL PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE, token_hash TEXT UNIQUE, expires_at TIMESTAMPTZ NOT NULL, used_at TIMESTAMPTZ, ip_address TEXT, created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP)` and `CREATE INDEX IF NOT EXISTS idx_reset_tokens_user ON public.password_reset_tokens(user_id)`. Either way, grant the API role `SELECT, INSERT, UPDATE, DELETE` on `public.password_reset_tokens` and `USAGE, SELECT` on `public.password_reset_tokens_id_seq`.
- A password, MFA or SSO sign-in that read the account before an unlock or take-back committed gets no session; where it used to get one it now answers password 401 `Incorrect username or password`, MFA 400 `MFA session expired or invalid` or SSO 401 `Sign-in expired. Please sign in again.`, and counts as no failed attempt. An unlock's `credentials_valid_after` is now the second after the unlock itself, so each unlock takes up to a second longer; a password, MFA or SSO sign-in made in that second is refused once (signing in again works), and a magic-link sign-in made in that second returns tokens that are then refused, with its link spent. The sign-in rehash no longer writes over a password changed after the sign-in read it. In multi-user mode `POST /api/v1/admin/users/profile/bulk` skips an administrator's own `identity.email` with `current_password_required`, also when the address is unchanged; `PUT /api/v1/admin/users/{id}` with the step-up check, or the self-service profile route, changes it (TASK-15681).
- A take-back after a chain of email changes removes the SSO links and suspends the API keys made since a week before the first change of the chain; it counted from the latest change, so a second change hid older ones. A self-service change made within 7 days of the change that recorded the previous address no longer moves `users.email_changed_at`, so every 7-day window read from it (the take-back link, the lock mail to the previous address, the `email_recently_released` refusal) ends 7 days after the first change and a later change no longer extends it. An unlock or take-back whose session rows cannot be revoked fails with the account still locked: `POST /api/v1/admin/users/{user_id}/security-unlock` and `POST /api/v1/auth/magic-link/verify` answer 500 (the link is spent) and `reset_admin_password` says the lock could not be cleared, where the unlock used to complete with the session rows unrevoked. A virtual-key or impersonation token minted by a request that checked the account before a take-back completed is refused (401). An SSO callback that read the account before a take-back answers 401 `Sign-in expired. Please sign in again.`, or 423 while the account is locked, before it writes its identity link; it used to write the link and only then be refused. A Slack or Discord actor id of non-ASCII digits is no longer read as a tldw user id (`²` answered 500) (TASK-15685).
- Self-service account creation refuses an address another account released in the last 7 days, the window of the `email_recently_released` refusal, counted from the chain's first email change; such an account could take the address, and the owner's take-back was then refused. `POST /api/v1/auth/register` answers 409 `Username or email already exists.` and the SSO callback 409 `Federated email already belongs to a local user`, as for an address in use; a household invite answers 500, as for a taken address (TASK-16141); magic-link auto-registration answers 401 `Invalid or inactive user`, with the link spent. Anonymous `/register` therefore now also answers 409 for a recently released address. An administrator can still create the account, or change another account's email to that address. A password-reset token is spent by a compare-and-set before the password is written, so of two concurrent redemptions one applies and the other answers 400 `This reset token has already been used`; a reset refused for a weak password leaves the token usable. A lock whose mail reached no address no longer writes an `auth.account.lock_email_sent` event. The previous-address lookup of `magic-link/request` and the `email_recently_released` read use a new index on `LOWER(users.previous_email)` (SQLite migration 112; PostgreSQL builds it at the owner start) (TASK-15685). **Before upgrading:** on PostgreSQL where the API runs as a role other than the schema owner, the API refuses to start with `AUTHNZ_CORE_SCHEMA_NOT_READY` while `password_reset_tokens.expires_at`, `used_at` or `created_at` is `timestamp` without time zone (a hand-made table; the owner start keeps it, and forgot-password on it fails without mail). Convert each of the three columns with `ALTER TABLE public.password_reset_tokens ALTER COLUMN <c> TYPE TIMESTAMPTZ USING <c> AT TIME ZONE 'UTC'`. The first owner start after the upgrade builds the index while holding a SHARE lock on `users` until that start's schema transaction commits: writes to `users` wait until then, reads do not. The build, with any wait behind an open write on `users`, must finish within the pool's 60-second statement timeout, or the start fails with `AUTHNZ_CORE_SCHEMA_NOT_READY`, and so does every restart that tries again. On a large `users` table, build the index first, as the owner: `CREATE INDEX CONCURRENTLY idx_users_previous_email_lower ON public.users (LOWER(previous_email))`; the start then finds it and builds nothing. If that build fails, drop the index and run it again, because the start skips an index that exists, valid or not.
- **The WebUI's model pickers offer a provider your own key serves, also when the server has no key for it.** `GET /api/v1/llm/providers`, `/llm/providers/{provider_name}`, `/llm/models` and `/llm/models/metadata` read a signed-in user's credentials: each commercial provider the user's own stored key serves at its vendor is listed on that key, usable, with the models that key lists (fetched with the user's key and cached per key). The admin override still hides a disabled provider and a denied model from everyone; a model off `allowed_models` is listed for a user whose own key serves the provider (TASK-15582). The listings stay public, and a request without credentials, or a user without such a key, gets the server's listing unchanged; a user's listing is marked `Cache-Control: private, no-store`. Saving or deleting a key on the LLM Provider Keys settings page refreshes the chat model pickers (TASK-15583).
- A server-side LLM call to an admin-disabled provider is refused before the gateway asks the provider for its model list, so the provider gets no request and the caller gets `provider_disabled`; an admin refusal that no endpoint maps is answered with its code's own message; and an LLM command group of `tldw-evals` given no subcommand prints its help without reading the AuthNZ database (TASK-15582).
- Mail send logs mask the recipient address (`o***@example.org`), and a failed SMTP send logs the exception type and SMTP reply code instead of the exception text, which can contain the address (TASK-15640).
- A `PATCH /api/v2/users/me/profile` error response that lists skipped entries no longer fails with 500 (TASK-15640).
- **Jobs quotas and the per-user limit on PostgreSQL for jobs whose owner was passed as a number.** Four schedulers pass the owner as an int; the quota checks failed on it and the per-user limit never applied. The owner is now stored and counted as text (TASK-15853).
- **Account-lock fixes in the WebUI.** A locked account's browser is signed out also when the lock is noticed right after a token refresh. Refusals on the emailed-link page take the keyboard focus. The reset page clears the password fields, lets a password manager save the new password under the account's address, and ties its errors to their fields. Active sessions no longer shows an empty "Suspended API keys" heading (TASK-15700).

### Removed

- **`LLM_EMBEDDINGS_ADAPTERS_ENABLED` and `LLM_EMBEDDINGS_L2_NORMALIZE` are retired and ignored** (TASK-13950.228). The first sent `POST /api/v1/embeddings` through each adapter's synchronous `embed`; the second made those vectors L2-normalized. **Before upgrading:** a deployment that set `LLM_EMBEDDINGS_ADAPTERS_ENABLED` now gets the endpoint's TTL cache, the circuit breaker, L2-normalized vectors (adapter vectors kept their own scale before) and the default path's error mapping; it can drop both variables. Notes semantic indexing still uses the adapters' synchronous `embed`.

## [0.1.47] - 2026-11-12

Promotes dev through PR #3443 and includes the changes already on main since
v0.1.46. See the [full change inventory](Docs/Development/releases/0.1.47-change-inventory.md).
The release also removes the inactive workflow-run checkout path from backend
CI and fixes whitespace flagged by pre-commit.

**Before upgrading:** Use Python 3.12 or later. Back up persistent data and stop
API and worker writers before starting the upgrade. Production installs should
check authentication secrets, PostgreSQL settings and outbound allowlists.
Review the WebSocket credential changes and the keyword/tag migration notes
below. Clients using deprecated query credentials should move to a supported
header or the bearer subprotocol.

### Added

- **Agent Tasks can execute and track work.** The encrypted message store introduced in 0.1.46 now feeds the executor. Tool calls carry a structured result envelope for inspection (#3042, #3231).
- **Semantic search for Notes.** Notes can be indexed by meaning for retrieval when embeddings are configured (#2862).
- **Per-user limits for shared model use.** Administrators can configure concurrency and usage quotas; usage recording now covers more LLM entry points. Personal provider keys are exempt from shared-provider quotas only when the request actually uses the caller's key (#3144, #3222, #3230, #3234, #3271, #3371, #3391, #3427).
- **audio.cpp TTS private-network opt-in:** `providers.audio_cpp.extra_params.allow_private_network` (default `false`, operator config only) lets a remote `base_url` (`allow_remote_base_url`) on a private or LAN address work without relaxing the global egress settings. It scopes requests to exactly the configured origin, public hosts included (any port; no `EGRESS_ALLOWLIST` entry needed under the strict profile); cloud metadata and link-local addresses stay refused (TASK-13950.11).

### Changed

- **Chat is easier to use on desktop and mobile.** The WebUI and extension improve the composer, message views, conversation header, and history sidebar. Streaming updates and local persistence do less work; mobile composer controls use tighter defaults (#3251, #3255, #3309–#3313, #3316, #3372, #3400).
- **Shared model credentials are no longer an implicit fallback on own-key paths.** This covers Character Chat, evaluations, document and RAG operations, and Study assistants. Configure a personal provider key where these routes require one (#3423, #3426, #3427, #3439, #3444).
- **Usage and pricing reporting.** Accounting now captures more streaming completions, includes cache tokens where supported, and improves pricing tier resolution and Gemini pricing coverage (#3286, #3306, #3346, #3350, #3413, #3422).
- **Runtime dependencies.** Python 3.12+ remains required. This release includes the Uvicorn 0.54.0 and tinycss2 1.5.1 updates already on main (#3327, #2977).
- **PostgreSQL connection pooling:** PostgreSQL deployments, including the production Docker image, now always use the bounded `psycopg_pool` pool (`pg_pool_size` defaults to 20; a checkout waits 30 s, then raises `PoolTimeout`). The unbounded fallback pool used when psycopg-pool was missing is removed, and psycopg-pool is now a core dependency. A connection whose tenant scope cannot be applied is discarded and the request fails, instead of proceeding with another account's session settings (TASK-13950.3).
- **Production detection is unified; upgrade warning.** `ENVIRONMENT`, `APP_ENV`, `DEPLOYMENT_ENV`, `FASTAPI_ENV`, `TLDW_ENV` or `ENV` set to `prod`, `production` or `live` (any case) now marks the runtime as production everywhere `tldw_production=true` did, and the reverse. An install that sets, for example, `ENVIRONMENT=production` or `APP_ENV=production` without `tldw_production` will now **refuse to start** on a weak or default secret: a `SINGLE_USER_API_KEY` that is a placeholder, shorter than 24 characters or not in the server-generated `tldw_<kid>.<secret>` format (unless `TLDW_ALLOW_LEGACY_SINGLE_USER_KEY=true`), the template `JWT_SECRET_KEY`, or SQLite under `AUTH_MODE=multi_user`. Set strong secrets before upgrading (`python -m tldw_Server_API.app.core.AuthNZ.initialize`). The same marker also turns on the other production-only guards: required connector-secret encryption, stricter RAG guardrails, no raw-SQL RAG fallback, fatal evaluations-migration failures, and Resource Governor enforcement for embeddings: with `RG_ENABLED=false`, any production marker now makes importing the embeddings module fail (TASK-13950.6).
- **Test seams are refused in production.** API server startup now fails in a production-like runtime when any test seam is set: `TEST_MODE`, `TESTING`, `TLDW_TEST_MODE`, `TLDW_ALLOW_TEST_FALLBACK_KEYS`, `SINGLE_USER_TEST_API_KEY`, `E2E_TEST_BASE_URL`, `MINIMAL_TEST_APP`, `JWT_SECRET_TEST_KEY`, `ENABLE_ADMIN_E2E_TEST_MODE`, `EVALUATIONS_TEST_DB_PATH`, `JOBS_TEST_NOW_EPOCH` or any `RG_TEST_*`. `PYTEST_CURRENT_TEST` no longer unlocks the public test JWT secret or the test API key in production (TASK-13950.6).
- **Media and Prompts keywords are case-insensitive and keep their display casing.** "Foo" and "foo" are one keyword, stored with the first-seen casing (Media no longer lowercases keywords on write), and lookups also fold ß/SS, accented capitals and NFC forms. On PostgreSQL, Media DB startup merges existing case-variant keyword rows into the earliest one (links move to it; the others are soft-deleted with `merge_parent_uuid` set) and then enforces a unique `LOWER(keyword)` index. The PostgreSQL Media keyword vocabulary is shared, so the first user's casing becomes every user's display casing. Ingestion keeps processor-extracted keyword casing, and the Prompts keyword endpoints return stored casing instead of lowercase (TASK-13950.5).
- **Collections (reading items) and Watchlists source tags are case-insensitive per user and keep their display casing.** Tags are no longer lowercased on write: "Foo" and "foo" are one tag, stored with the first-seen casing, and tag lookups, filters, OPML export and content-alert source constraints also fold ß/SS, accented capitals and NFC forms. On first open after upgrade (SQLite and PostgreSQL), each user's case-variant duplicate tags are merged into their earliest row (tagged items and sources move to it, the duplicates are deleted), and a unique case-insensitive index per user is enforced. Tags are never merged across users. Existing tags keep their stored lowercase names (TASK-13950.5).
- **Admin webhooks, `github_create_issue` and GitHub repository sync follow the general egress policy:** ports other than 80, 443 and 8080 are refused unless `WORKFLOWS_EGRESS_ALLOWED_PORTS` lists them, so an admin-webhook receiver on a port such as :8443 or :5678 needs it set. When `ENVIRONMENT`, `APP_ENV` or `ENV` is `prod` or `production`, the strict profile denies every host not in `EGRESS_ALLOWLIST` or `WORKFLOWS_EGRESS_ALLOWLIST`, so production deployments without an allowlist must add the receiver hosts and `api.github.com` (TASK-13950.11).
- **audio.cpp TTS `base_url` credentials:** a loopback `base_url` with userinfo (`user:pass@`) has been refused since the audio.cpp client moved to `core.http_client`, as a raw `ValueError`. It, and one with `allow_private_network` on, now fails with a clear `TTSValidationError`. A remote `base_url` without the opt-in still sends its userinfo as Basic auth, as before. A `base_url` with an invalid port is now a `TTSValidationError` too (TASK-13950.11).
- Deprecated: ACP and Prompt Studio WebSockets (`/api/v1/acp/multiplex`, `/api/v1/acp/sessions/{id}/stream`, `/api/v1/acp/sessions/{id}/ssh`, `/api/v1/prompt-studio/ws`, `/api/v1/prompt-studio/ws/{project_id}`): credentials in the `?token=` / `?api_key=` query and in the `x-api-key, <key>` subprotocol still work but log a deprecation warning; send `Authorization: Bearer`, `X-API-KEY`, or the `bearer, <token or key>` subprotocol instead. These routes now authenticate through the core WebSocket resolver, so revocation, API-key scope and single-user rules match HTTP, which narrows two things ACP did on its own: the `API_KEY` environment variable is no longer accepted as a second single-user key next to a different `SINGLE_USER_API_KEY` (it still applies when `SINGLE_USER_API_KEY` is unset), and a `?token=&api_key=` pair is resolved by `get_auth_principal`, the shared HTTP resolver, as it resolves both headers: the JWT first, and the API key only when the JWT is refused with 401. It also widens one: `SINGLE_USER_TEST_API_KEY` is now accepted wherever HTTP accepts it, under pytest or with `TEST_MODE`, `TLDW_TEST_MODE` or `TESTING` set (ACP required an explicit pytest runtime). Only a Bearer-scheme `Authorization` header counts as a WebSocket credential, so a reverse proxy's `Authorization: Basic` on the upgrade no longer hides the query or bearer-subprotocol credential. An API key without the route's scope now closes with 4403 instead of 4401, and the ACP clients no longer retry 4403 (TASK-13950.7).
- Deprecated: the Watchlists run stream WebSocket (`/api/v1/watchlists/runs/{run_id}/stream`) still takes `?token=` / `?api_key=`, which the WebUI's watchlists-stream client sends, but logs a deprecation warning. It and the Sandbox run stream (`/api/v1/sandbox/runs/{run_id}/stream`) now authenticate through the core WebSocket resolver, so they accept the `bearer, <token or key>` subprotocol (and echo `bearer`) and match HTTP: a JWT for a missing or inactive user is refused (the old copies checked only its signature and revocation), a JWT is not accepted in single-user mode, `SINGLE_USER_TEST_API_KEY` is accepted under pytest or with `TEST_MODE`, `TLDW_TEST_MODE` or `TESTING` set (they required an explicit pytest runtime), a Watchlists `?token=&api_key=` pair falls back to the key when the JWT is refused with 401, and an API key without the `read` scope closes with 4403 instead of 4401. On Watchlists a header credential (`Authorization: Bearer`, `X-API-KEY` or the bearer subprotocol) now takes precedence over `?token=` / `?api_key=`, and the query is not read; the old code took `?token=` instead of the `Authorization` header and `?api_key=` instead of `X-API-KEY`, then verified that token, from either place, ahead of any API key, so `?api_key=` lost to an `Authorization: Bearer` JWT (TASK-13950.7).
- Deprecated: the Persona stream WebSocket (`/api/v1/persona/stream`) still takes `?token=` / `?api_key=`, which the WebUI's persona-stream client falls back to for a credential that is not subprotocol-safe, but logs a deprecation warning once per connection; the voice assistant WebSocket (`/api/v1/voice/assistant`) likewise still reads `?token=`, with the warning, when its `auth` frame carries no token (the voice SDKs send the token in both). Both now verify credentials through the core WebSocket resolver, so revocation, API-key scope and single-user rules match HTTP. For the voice assistant that means a JWT for a missing or inactive user is refused (it checked only the signature and revocation), a JWT is not accepted in single-user mode, and `SINGLE_USER_TEST_API_KEY` is accepted wherever HTTP accepts it, under pytest or with `TEST_MODE`, `TLDW_TEST_MODE` or `TESTING` set: the shared gate replaces voice's own pytest-only one. Its `auth` frame token is verified alone, so a handshake `X-API-KEY` cannot stand in for a refused frame token. On Persona a `?token=&api_key=` pair, or a header token beside `X-API-KEY`, falls back to the key only when the JWT is refused with 401 (it fell back on any refusal), and a header credential (`Authorization: Bearer`, `X-API-KEY` or the bearer subprotocol) now takes precedence over the query, which is then not read; the old code read `?token=` ahead of the bearer subprotocol, and fell back from a refused header token to `?api_key=`. An API key without the `read` scope still closes with 4401 on both. The voice assistant's `auth` frame protocol and close codes are unchanged (TASK-13950.7).
- The audio streaming WebSockets (`/api/v1/audio/stream/transcribe`, `/stream/tts`, `/stream/tts/realtime`, `/chat/stream`) and realtime speech (`/api/v1/audio/realtime`, `/v1/realtime`) now authenticate through the core WebSocket resolver; the `{"type": "auth", "token": ...}` first frame and the single-user cookie, whose clients may send `config` first, work as before; with the cookie, an `auth` frame without a token now keeps the cookie session (it closed 4401). A handshake credential (`Authorization: Bearer`, `X-API-KEY`, or the `bearer, <token or key>` subprotocol, now accepted and echoed) is verified before the socket is accepted, so a refused one now fails the WebSocket handshake before accept (uvicorn answers HTTP 403 with no close code; the Starlette test client reports close 4401) instead of closing 4401 after accept. Without one the socket is accepted only to read the auth frame: a first frame that is not an auth frame now closes 4400 instead of 4401 (no shipped client checks the code), a first frame over 16,384 characters is refused 4400 without being parsed, and nothing is read after it. Verification matches HTTP: an API key is accepted in the auth frame and as a bearer in multi-user mode (only a JWT was), a JWT for an inactive user and a service token are refused, `SINGLE_USER_TEST_API_KEY` follows the shared test gate, a single-user key from outside `SINGLE_USER_ALLOWED_IPS` closes 4401 instead of 1008, an unavailable credential store closes 1011, and the caller's organizations and teams come from HTTP's membership check rather than unchecked JWT claims, so team-scoped BYOK credentials now apply on `/chat/stream` and the TTS streams as they do over HTTP. A scoped JWT's or multi-user key's allowed endpoints and paths (4403) and call quota (4003, or 1008 with `AUDIO_WS_QUOTA_CLOSE_1008`) are unchanged. Deprecated: `?token=`, still read only with `AUDIO_WS_ALLOW_QUERY_TOKEN_AUTH` set, logs a deprecation warning and is verified like `Authorization: Bearer`, so it also takes a JWT in multi-user mode (it took only an API key); `?api_key=` is not read, with or without the setting (TASK-13950.7).
- The voice assistant WebSocket (`/api/v1/voice/assistant`) reads its `auth` frame through the same core first-frame resolver. Its frames and close codes are unchanged, except that a first message that is not JSON now gets `auth_error` "Expected AUTH message" and 4400 (it closed 1011), and an `auth` frame without a token also accepts a credential on the upgrade request before the deprecated `?token=`; `?api_key=` is not read, as before (TASK-13950.7).

### Fixed

- **Audio Studio and workspace links:** Audio preview and download validate media ticket destinations. Workspace diagnostics links only to the supported runtime configuration page.

- **Recoverable chat history and cancellation.** Stop works before the first token, and permanent history erasure coordinates recoverable copies so deleted data cannot reappear through legacy history (#3368, #3431).
- **Authentication and administration.** Sign-in links are consumed atomically, verification-email diagnostics omit secrets, and admin alert history reports the correct results (#3428–#3430).
- **PostgreSQL and background jobs.** ChaChaNotes operations keep their intended transaction and tenant scope across requests, WebSockets and background work; job completion verifies current ownership before persisting results (#3082, #3092, #3293, #3295, #3297, #3312, #3323).
- **Audio processing.** Audio jobs renew leases and preserve retry state, while model adapters coordinate loading and cancellation to keep in-use engines available (#3257, #3259, #3260, #3262, #3274, #3280, #3281, #3291, #3303).
- **RAG and evaluations.** A streamed RAG answer is emitted once, and the benchmark judge receives the inputs it needs to score the answer (#3445, #3447).
- **Workflow and media recovery.** Workflow cancellation stops sibling steps and cleans up detached work; media and knowledge flows improve error handling, state recovery, and source navigation (#3194, #3196, #3204, #3290, #3298, #3308).
- The TTS realtime, voice chat and TTS streaming WebSockets re-raise the server's own cancellation when it lands in their cleanup; they raised a new `CancelledError` that escaped the host's cancel scope, which the test client reported as `concurrent.futures.CancelledError` at teardown (TASK-13950.7).
- **Workflows `podcast_rss_publish` SSRF:** the remote seed-feed fetch now goes through `core.http_client`, so the egress policy (including private and link-local addresses) is enforced on the URL and every redirect hop, and the body is capped at 20 MiB. A refused URL returns `remote_seed_blocked_egress`, and a non-XML seed body returns `invalid_feed_xml` instead of raising. The 15 s remote-seed timeout now bounds the whole download, not each socket operation (TASK-13950.11).
- **ACP MCP streamable-HTTP transport SSRF:** requests now go through `core.http_client`, so the egress policy is checked on the address the connection uses (a DNS answer that changes to loopback after `validate_mcp_http_url` is refused) and env proxies are no longer read. Redirects are still not followed. With `allow_private_network` (or `ACP_ALLOW_PRIVATE_MCP_HTTP`) the configured private origin is admitted on any port, but cloud metadata and link-local addresses are refused. Without it, the default egress policy now applies, including its port list (80, 443, 8080; `WORKFLOWS_EGRESS_ALLOWED_PORTS`) and, in production, the strict profile's host allowlist (`EGRESS_ALLOWLIST`) (TASK-13950.11).
- **ACP MCP-over-SSE transport SSRF:** the SSE stream and the JSON-RPC POSTs now go through `core.http_client` (`astream_sse` and `afetch`), so the egress policy is checked on the address each connection uses and on every SSE redirect hop, and env proxies are no longer read. The SSE stream follows same-origin redirects only, so configured headers never reach another origin; POSTs still do not follow redirects. The private-network opt-in behaves as for the streamable-HTTP transport and applies only to the configured SSE origin, never to a server-supplied POST URL on another origin. `astream_sse` gains the `configured_endpoint` scope that `afetch` already takes, and an `allow_cross_origin_redirects` switch (TASK-13950.11).
- **MCP `web.fetch` SSRF:** the default fetch client now streams through `core.http_client.astream_bytes`, so the egress policy is enforced on the address the connection uses (a DNS answer that changes to a private address after the outbound-policy check is refused as `outbound_policy_denied`) and env proxies are no longer read. The outbound policy and robots check on every redirect hop, the byte cap and the timeout are unchanged (TASK-13950.11).
- **Admin webhook delivery SSRF:** `AdminWebhooksService.deliver` (incident `notify-webhooks`) now sends through `core.http_client.afetch`, so every attempt checks the egress policy (loopback, private and link-local addresses, operator allow/deny lists) and pins the resolved IP, and env proxies are ignored. A refused URL is logged as a failed delivery with no retries. Signing, headers, backoff, timeouts and the no-redirect rule are unchanged (TASK-13950.11).
- **Workflows `github_create_issue` egress:** the issue POST now goes through `core.http_client.apost`, so the egress policy (including the operator allow/deny lists and a private or link-local DNS answer for `api.github.com`) is checked before the token is sent, the resolved IP is pinned, and env proxies are ignored. A refused request returns `github_api_blocked_egress`. Valid requests and responses are unchanged (TASK-13950.11).
- **Ingestion Sources GitHub sync SSRF:** remote `git_repository` sources fetch the GitHub API through `core.http_client.stream_response` instead of `urlopen`. Every hop, redirects included, must stay on `https://api.github.com` and pass the egress policy, and its resolved IP is pinned, so a redirect can no longer carry the access token to another host or a private address. Env proxies are ignored, and the blob size cap still stops the read while streaming. A refused or failed request now fails as a `ValueError`, which the sync records as a failed item or a failed job as before. A control character in a stored `repo_url` now fails that one sync job instead of stopping the ingestion worker for every user (TASK-13950.11).
- **Standalone HTML generation egress:** provider completions now go through `core.http_client` (`astream_bytes`) instead of a bare `httpx.AsyncClient`, so a provider host that resolves to a private address is refused before any request and the loopback llama.cpp/Ollama adapters are allowed only on their own configured origin; `astream_bytes` gained `configured_endpoint=` (TASK-13950.11).
- **audio.cpp TTS client SSRF:** requests now go through `core.http_client`: one attempt, no redirects, and the egress policy checked on the address the connection uses. A loopback `base_url` (the default and the managed sidecar) is admitted for its exact origin. With `allow_remote_base_url` a remote server now gets the default egress policy, so a private, link-local or metadata address is refused (`TTSConfigurationError`, `EGRESS_DENIED`) unless the operator's egress settings allow it, only ports 80, 443 and 8080 are allowed unless `WORKFLOWS_EGRESS_ALLOWED_PORTS` lists others, and under the strict profile (`ENVIRONMENT=prod`) the host must be in `EGRESS_ALLOWLIST` or `WORKFLOWS_EGRESS_ALLOWLIST` (TASK-13950.11).
- **Audio Studio ACE-Step egress:** every ACE-Step request now goes through `core.http_client` instead of a raw `httpx.AsyncClient`, scoped to the exact origin `AUDIO_STUDIO_EXTERNAL_ENDPOINT_ALLOWLIST` admitted. A local ACE-Step server on a private address and any port still works, but an allowlisted host whose DNS answer is a cloud-metadata or link-local address is refused before anything is sent (`ace_step_endpoint_refused_by_egress_policy`, not retried), the resolved address is pinned, and env proxies are no longer read unless `HTTP_TRUST_ENV` is set. Redirect handling, request bodies, the bearer header and timeouts are unchanged (TASK-13950.11).
- **Qwen3-ASR vLLM upload egress:** the unplanned vLLM branch (`[STT-Settings].qwen3_asr_vllm_base_url`) now uploads through `core.http_client` like the planned branch, scoped to the configured server's exact origin. A local vLLM server on a private address and any port still works; a cloud-metadata or link-local DNS answer is refused before the audio is sent, the resolved address is pinned, a URL with userinfo is refused, and env proxies are no longer read unless `HTTP_TRUST_ENV` is set. The request, its 300 s timeout and the no-redirect rule are unchanged (TASK-13950.11).
- **audio.cpp STT certificate pins:** with the aiohttp transport, the per-transcription session now comes from the new `core.http_client.create_aiohttp_session`, so `HTTP_CERT_PINS` pins for the audio.cpp host are enforced and the default User-Agent and TLS floor match the shared session. Requests were already egress-checked through `afetch` (TASK-13950.11).
- **Managed OCR readiness probe egress:** `wait_for_managed_http_ready` (llama.cpp and ChatLLM OCR) now probes through `core.http_client` instead of `http.client`, scoped to the exact configured origin (`*_OCR_HOST`/`*_OCR_PORT`, the OCR profile or `CHATLLM_OCR_HEALTHCHECK_URL`). A local server on any private address and port is still probed, redirects are still not followed, and a host whose DNS answer is a cloud-metadata or link-local address is refused at once instead of being polled. The probe paths, interval and per-probe timeout are unchanged (TASK-13950.11).
- **http_client pinned connections fall back through the vetted addresses:** a connection pinned to an egress-approved address now tries the next approved address from the same DNS answer when the connect is refused or times out, instead of failing. A configured `localhost` endpoint that resolves to `::1` first therefore reaches a server listening only on 127.0.0.1 again, on the httpx and aiohttp paths, streams, downloads and the certificate-pin check. Nothing is re-resolved, Host and SNI are unchanged, an address the policy did not approve is never tried, and at most 4 addresses are tried. Every try but the last caps its connect phase at `HTTP_CONNECT_TIMEOUT` (default 5 s) and the last uses the request's own connect timeout, so a host whose addresses all fail costs at most 3 × `HTTP_CONNECT_TIMEOUT` plus that timeout. The certificate-pin preflight shares one `HTTP_CONNECT_TIMEOUT` budget across addresses, so it blocks no longer than before. `afetch`, `apost` and `fetch` (httpx) with no `timeout` now use the client's configured timeout instead of running with none; pass `timeout` explicitly to override it (TASK-13950.11).
- The Persona stream WebSocket accepts the single-user API key (`X-API-KEY`, `Authorization: Bearer`, the bearer subprotocol or the deprecated `?api_key=`); it checked the key with the multi-user API-key manager and refused it on every channel (TASK-13950.7).
- WebSockets that echo the bearer subprotocol (Persona, Workflows, Sandbox, Watchlists, ACP, Prompt Studio) echo the marker as the client offered it, so a client that sends `Bearer` rather than `bearer` completes a browser handshake (TASK-13950.7).

### Removed

- ACP and Prompt Studio WebSockets no longer accept `Authorization: X-API-KEY <key>` or the `api-key, <key>` subprotocol; no client sent either (TASK-13950.7).
- The Sandbox run stream WebSocket no longer reads a credential from `?auth_token=` or, with signed URLs off, `?token=`; no client sent either. A signed `log_stream_url`'s `token` and `exp` are unchanged (TASK-13950.7).
- The Persona stream WebSocket no longer accepts MCP-issued JWTs (from `/api/v1/mcp/auth/token`), which it tried when AuthNZ refused a token and which carry no AuthNZ revocation check; no client sent one. Use an AuthNZ access token or an API key (TASK-13950.7).
## [0.1.46] - 2026-10-01

Promotes development changes since 0.1.45 through PR #3073. See the
[change inventory](Docs/Development/releases/0.1.46-change-inventory.md).

### Added

- **Ambient Persona Buddy:** idle-only companion modes, global and per-Persona preferences, accessible controls, reduced-motion support, and visual-pack review, activation and fork workflows. The companion does not make runtime model calls (#2817, #3056).
- **Workspace Persona startup:** preserve strict startup receipts and selected Persona context (#3041).
- **VN recovery and media feedback:** recover VN commands and show source hints when extraction fails (#3028, #3050).
- **Authenticated Email uploads:** include the merged upload, tenancy, privacy and search work (#3023).
- **Agent-task message storage:** keep raw messages in a separate encrypted, owner-scoped store while automation tables remain metadata-only. This release includes the storage/authoring slice; executor integration remains separately tracked (#3039).

### Changed

- **Python 3.12 or newer is required.** FastAPI is updated to 0.142.1; upgrade the runtime before installing (#3053, #3065).
- **Resource Governance:** use one enable switch and the shared policy resolver. Disabled governance does not construct a governor; authentication fallback and safety-net relief follow that policy (#3066, #3068, #3070).
- Reuse the shared SSE adapter helpers and move root implementation plans into `Docs/Plans/` (#3040, #2979).

### Fixed

- **Chat account isolation and persistence:** bind drafts, retries, saved images, Character/Knowledge QA settings and conversations to the correct account across navigation and reconnects; repair stale requests, temporary-mode reads and mirror deletion (#2979, #3038, #3046, #3062, #3064).
- **PostgreSQL reliability:** repair authentication, Notes/search, profile updates, Sync, Jobs startup, saved-view conflicts and connection handling while preserving existing transaction and write-guard behavior (#2979).
- **Personal Context Sync progress:** finish an authority row once it is staged, so a relay deadline cannot strand a pending envelope and block later pushes or pulls (TASK-13410, #3078).
- **Authentication and diagnostics:** enforce capability-disclosure and llama.cpp authentication, preserve AuthNZ startup causes and profile-version reasons, and protect Audio status routes (#3003, #3008, #3047, #3063, #3058).
- **AuthNZ setup privacy:** automatic key generation no longer prints secret values; explicitly requested interactive generation retains manual-copy output.
- **Workflow reliability:** repair Study, evaluation, World Book, media/audio and command-palette findings from the merged engineering sweep (#2979, #3011).
- **CI and platform checks:** repair admission/shard reporting, latent frontend tests, Buddy browser acceptance, and macOS guest boot/payload cleanup (#3036, #3044, #3054, #3056, #3022, #3051).

Broader certification and remaining UAT/native follow-ups stay separately tracked;
this release does not claim a fresh full certification pass.

## [0.1.45] - 2026-09-27

> Patch release. Rolls up the dev changes merged after 0.1.44 (#3029, #3030, #3032).
> See the [change inventory](Docs/Development/releases/0.1.45-change-inventory.md) and
> [release plan](Docs/superpowers/plans/2026-09-27-release-0.1.45-plan.md). The protected
> frontend source is unchanged since 0.1.44.

### Fixed

- **Trusted license gate no longer posts a false policy failure for runs that never produced a verdict.** A run cancelled before or during evaluation, by hand or by the workflow's own cancel-in-progress when a newer run starts, posted `failure` on `frontend-license-policy/trusted/*` and blocked the PR. The publisher now runs only when evaluation reached a verdict, so those runs leave `pending`, which is still fail-closed. The gate runs on `pull_request_target`, which executes the default branch's workflow file, so this release is what puts the fix into effect (#3029, #3032; TASK-13361).
- **SQLite users bootstrap under sqlglot 30.20.0.** This is dev's equivalent of the fix 0.1.44 shipped, reconciled on merge to keep 0.1.44's backend-scoped check. The canonical SQLite users DDL is now one module constant shared by startup and its tests, and a positive test pins it (#3030).

### Changed

- Backlog ledger: six core-review tasks closed after verification against the code, and TASK-13386 filed (#3029).

## [0.1.44] - 2026-09-27

> Draft release candidate. Includes all 272 commits and 37 merged PRs
> after `v0.1.43` through `35d6dd90d4c3b703a753efdbd926e30af4f9eac5` (PR #3025),
> plus the prior closure records. See the [complete change inventory](Docs/Development/releases/0.1.44-change-inventory.md)
> and [release plan](Docs/superpowers/plans/2026-09-27-release-0.1.44-plan.md).

### Added

- **Chat Macros v1.1** — Guided and YAML authoring, import/export, cloning, validation and named output-profile editors; built-ins remain immutable (#2951).
- **Workspace Persona provenance** — Persist local startup selection, opt-out and origin together, redact inaccessible origins and prevent forged import provenance (#2963).
- **Chat history and fork foundations** — Owner-validated history selection and independent local-copy identities/assets in the WebUI and full-page extension (#2968). Native fork contracts, retained-context projection and operation storage are groundwork; no public native-fork flow is exposed yet (#3002).
- **VN generation recipes** — Snapshot generation settings at acceptance and replay failed-slot recipes on Retry; Regenerate uses current settings (#3015).

### Changed

- **Authentication and tenant isolation** — Enforce cross-user ownership across endpoints, storage, workflow and worker access; PostgreSQL core-chat RLS, owner-isolation tests and auth/scope/RLS ratchets. Audio diagnostics and warm-up require admin access; provider-initializing TTS health/catalog requires authentication (#2985, #2986, #2991, #2993, #2995, #2998, #2999, #3005, #2968).
- **CI and licensing** — Separate event concurrency so required gates report, run licensing admission before dependent gates, reduce audit clone depth, add Kanban/ACP/MCP coverage and timezone guards, and ship the canonical MCP GPL text (#2981, #2987–#2990, #2997, #3004, #3007, #3010, #3013).
- **Release records** — Carry completed 0.1.43 post-publication review records and prepare consistent 0.1.44 metadata, source manifest and proposed legal dates. Update architecture/workflow inventories and record reproducible missing-agent macOS VM startup recovery (#3014, #3017).

### Fixed

- **Release review** — Verify named PostgreSQL chat-isolation policies at startup, enforce isolation ratchets in required CI, reject stale/timed-out merge checks, return bounded errors for corrupt selected history metadata, retain invalidated history leases during automatic restore, and localize macro settings controls. See [review follow-up](Docs/Development/releases/0.1.44-review-follow-up.md).
- **Post-release review repairs** — Clear denied chat selection safely, improve sign-in recovery copy, normalize image detail, restore readiness compatibility, include production configuration in packages, and isolate test fixtures and diagnostics (#2978).
- **Core reliability** — Correct share-link signing/error handling, PostgreSQL Notes slides candidates, duplicate RAG metric counting, MCP tab/carriage-return preservation, UTC timestamp interpretation, MLX cache ownership and other independently reproduced core defects (#2980).
- **Cancellation, OCR and Sync** — Propagate cancellation, preserve OCR input until consumed, keep withheld Sync envelopes reachable, and expire abandoned blob uploads so quota is released (#2982, #3006).
- **MCP and integration** — Remove ineffective SQL denylist filtering while retaining parameterized-query boundaries; fix MCP test failures and media auth import boundaries; remove production branching on pytest environment state (#2996, #2997, #3012, #2983).

- **Audio resampling and MCP tests** — Actually resample buffered audio through the existing fallback when librosa is unavailable; correct MCP assertions and parser requirements (#3024, #3025).
- **SQLite bootstrap compatibility** — Validate the canonical AUTOINCREMENT constraint structurally so sqlglot 30.20.0 can initialize the users database; retain the guard’s schema and write boundaries.

### Upgrade requirements and limits

- Chat NetworkError status/retry translation remains a separately tracked known defect (#3026, TASK-13381).
- Back up persistent data and **drain all API, worker and direct database writers** before registered per-user schema migrations. Restart only compatible binaries. Mixed-version rolling upgrades and data-preserving rollback to old binaries are unsupported (#2963, #2968, #3002).
- PostgreSQL application credentials must use a **NOSUPERUSER, NOBYPASSRLS role that does not own content tables**; migrations still run as the owner. Existing deployments using a privileged application role will fail startup until corrected. Existing pgvector tables require owner-prefixed migration to be listed; previously issued ownerless Chatbook signed URLs stop verifying (#2985).
- Native fork storage/projection is preparatory; later fork recovery/synchronization remains separate. Broader UAT and certification are separately tracked; targeted regressions do not establish a fresh full-matrix pass. See [#2963](https://github.com/rmusser01/tldw_server/pull/2963), [#2985](https://github.com/rmusser01/tldw_server/pull/2985), and [#3002](https://github.com/rmusser01/tldw_server/pull/3002) for migration/compatibility details.

## [0.1.43] - 2026-09-20

> Published release. Includes all 616 development commits after `v0.1.42`
> through `d72b1d2850ea947b6d12cac19f6b95867b68a580` (PR #2970), plus release
> reconciliation. See the [complete change inventory](Docs/Development/releases/0.1.43-change-inventory.md)
> and [release plan](Docs/superpowers/plans/2026-09-20-release-0.1.43-plan.md).

### Added

- **OSCE and advanced quizzes** — Added scenario-based OSCE practice, advanced
  profile contract fixtures, and generation observability metrics (#2943–#2946,
  #2948).
- **Prompt recipes and writing** — Added structured single-text prompt recipes,
  the compact composer Improve action, and configurable Writing Predict/Fill
  service prompts. Generation and persistence retain their selected account,
  source revision and request ownership (#2947, #2931).
- **Visual-novel asset recovery** — Added generation preflight and targeted
  recovery aligned with effective worker/model configuration (#2954).

### Changed

- **Scheduled tasks** — Bound model overrides to usable configured providers
  during authoring, with explicit feedback for unavailable choices (#2942,
  #2949).
- **Navigation** — Exposed Explainer in WebUI and extension navigation (#2953).
- **macOS sandbox validation** — Added reproducible real-guest failure drills
  for readiness timeout, capability/protocol/workspace mismatches and launchd
  restart recovery; preserve guest output and bound cancellation cleanup
  (#2955, #2960, #2962, #2964, #2965).
- **Release metadata** — Prepared package, FastAPI, README, documentation and
  protected frontend source records for 0.1.43. The 0.1.42 record remains immutable.

### Fixed

- **Release review repairs** — Preserve image detail on retry/regeneration; clear
  missing-chat loading state; retire media requests, bulk mutations and Undo on
  account changes; scope local collections/favorites; redact anonymous local-model
  paths while retaining setup resume; enforce finite OSCE request admission and
  clean up focus lifetimes. Original-release transport, scheduled execution,
  webhook, clone receipt, Notes and client contract fixes are tracked in the
  [Qodo ledger](Docs/superpowers/plans/2026-09-20-release-qodo-remediation.md).
  Unscoped legacy collections/favorites remain stored but are not assigned to an
  account automatically.
- **Authentication and account isolation** — Serialized credential mutations,
  preserved workspace identity during login, prevented private conversation,
  draft, Character selection/default, notification and study-source state from
  crossing accounts, and enforced tenant ownership for shared prompt records
  (#2967, #2969, #2970).
- **Chat and provider behavior** — Preserved tab-specific drafts and restore
  targets, selected providers/models, canonical saved turns and regeneration
  variants; recovered safely from browser-storage and streaming failures.
  Required saved setup models and discovered external llama.cpp vision
  capabilities. Retained source evidence and truthful partial-retrieval errors
  (#2967, #2969, #2970).
- **PostgreSQL and data lifecycle** — Repaired portable queries, timestamps,
  migration/sync-trigger compatibility, sequence allocation, ownership checks
  and transaction lifetimes across Notes/Graph, Characters, World Books,
  Flashcards/Study Packs, media, prompts, auth and MCP. Removed request-time
  schema writes that caused repeated initialization and shutdown failures
  (#2967, #2969, #2970).
- **Study, ingestion and interface recovery** — Restored Study Pack worker
  startup and pending/failure feedback, review analytics and billing usage;
  fixed Notes/Media handoffs, literal searches, source links, Quick Ingest
  singular wording, password-rule guidance and overlapping controls
  (#2967, #2969, #2970).
- **Verification** — Retained fresh SQLite/PostgreSQL single-/multi-user UAT
  evidence, repaired historical fixtures and frontend coverage/workflow checks,
  and reconciled the release transport security tests with newer persistence
  behavior. The prior complete UAT matrix remains a failed historical run;
  targeted repairs do not constitute a fresh full-matrix pass.

### Upgrade and release qualifications

- **Review follow-ups** — Rejected transport-owned credential headers and malformed
  JSON-RPC replies; repaired refresh cancellation, browser speech fallback, batch
  ingest identifiers, presentation recovery translations, readiness compatibility
  fields and deleted-link pagination. Scheduled runs now retain execution claims
  across lease replacement and retry terminal-write failures; macro final replies
  commit atomically and destructive Personal Context requests validate strictly.
  See the [Qodo disposition ledger](Docs/superpowers/plans/2026-09-20-release-qodo-remediation.md).
- Back up persistent databases and files before upgrading; review the included
  migrations and verify the selected SQLite/PostgreSQL deployment after upgrade.
- UAT261's exact-output criterion remains open by requester direction. A fresh
  complete four-configuration UAT pass has not been established for this candidate.
- Broader supply-chain, lifecycle, capacity and global frontend strictness work
  remains separately tracked (TASK-13013.7/.8/.9 and TASK-12116).
- Protected frontend source remains under PolyForm Perimeter 1.0.1. The proposed
  release-specific Countdown grant adds AGPL-3.0-only on September 20, 2028 at
  12:00 UTC, subject to requester review before publication. No protected
  frontend binary is included in server PyPI or GHCR publications.

## [0.1.42] - 2026-09-10

> Rollup coverage: frozen `dev` commit
> `6c4bdcbc48f4fe4bab7019d59ad8cf962ab240da`, through PR #2941, plus
> the trusted license-gate bootstrap on `main`. This refresh includes the
> original July candidate and the subsequent merged development train.

### Added

- **Chat And Service Prompts** — Added chat macros, prompt improvement/review
  workflows, scoped conversation history, resumable character-chat contracts,
  and service-prompt customization for titles, ingestion, summaries, document
  insights, study assistance, and writing (#2618, #2771, #2799, #2833, #2811,
  #2812, #2867, #2868, #2880–#2882, #2887, #2901, #2904, #2907, #2913,
  #2914, #2923, #2926, #2930).
- **Notes And Personal Context** — Added notes/link/organization/attachment and
  task-activity synchronization, personal-context profile and ongoing sync
  surfaces, and shared-workspace cloning (#2775, #2781, #2782, #2784–#2788,
  #2793, #2794, #2813, #2818, #2823, #2844, #2845, #2886).
- **Research And Presentations** — Expanded article extraction, ClinicalTrials
  and PMC discovery, and Research Workspace workflows. Added default-off
  standalone HTML presentations with Jobs generation, immutable versions,
  strong-ETag editing, attachment downloads, and a text-only outline; the WebUI
  does not execute or preview generated HTML (#2769, #2776, #2792, #2800,
  #2802, #2808, #2809).
- **Audio, Persona And MCP** — Added OpenRouter/generic TTS gateways,
  audio.cpp TTS support, a realtime speech endpoint, Migu/persona voice and
  buddy workflows, and MCP Unified HTTP/SSE transports (#2751, #2599, #2572,
  #2861, #2884, #2902, #2906, #2908, #2927, #2928, #2933, #2934).
- **Administration And Automation** — Added durable webhook delivery and
  producer activation, admin workflow improvements, automation-definition and
  agent-task execution surfaces, and a production reference deployment with
  health, backup, and rollback checks (#2806, #2798, #2801, #2803, #2804,
  #2840, #2841, #2842, #2846, #2879, #2900, #2905, #2925).

- **Embeddings Workflow Architecture** — Added the inline embeddings workflow
  facade and hardened its runtime and CI contracts.
- **Skills Live Certification** — Added strict live-integration certification
  for Skills discovery and execution.
- **Capacity Measurements** — Added a reusable HTTP steady/overload/recovery
  runner with explicit workload thresholds, artifact identity checks and fresh
  queue, pool and storage observations. A passing profile measures only its
  configured operating envelope.

### Changed

- **Provider Credentials** — Consolidated server-side provider credential
  resolution across Chat, RAG, embeddings, and audio, with fail-closed BYOK
  handling and safer streaming behavior.
- **Frontend Licensing And CI Admission** — Applied the protected frontend
  source-available boundary, bootstrapped the trusted license gate, repaired
  protected-branch prerequisites, and prepared license-first PR sequencing.
- **Jobs Admission** — Hardened admission transactions, quotas, idempotency,
  and concurrent capacity enforcement.
- **Release Metadata** — Bumped package, FastAPI, README, release-note, and
  MkDocs metadata to `0.1.42`.

### Fixed

- **Buddy Artwork Credits** — Preserve and validate artwork attribution across
  Buddy copies and native visual-pack exports/imports. Added lifecycle coverage
  for bounded visual-pack loads across live route updates (#2940, #2941).

- **Release Hardening** — Repaired worker package/configuration inputs and added
  backend image import checks. Enforced SQLite foreign keys during erasure and
  removed raw exception details from DSR logs, ACP health, and embedding requeue
  warnings. Aligned shared frontend dependency majors and added strict checks
  for URL/API-key guards and request timeout selection. Restored shared UI hook
  enforcement, corrected moderation/workflow clocks, validated local model
  directories before loading, and honored manual CI comparison base commits.
- **Voice And Privacy Follow-up** — Prevented delayed voice-message saves from
  discarding newer turns, reset empty-conversation token totals, and removed raw
  exception text from additional DSR preview and erasure diagnostics.

- **Authentication And Data Integrity** — Hardened trusted-proxy identity and
  login lockout isolation, embeddings authentication/metrics access, SQLite
  migration atomicity and recovery, media-original cleanup, and session-schema
  compatibility (#2838, #2857, #2859, #2627, #2612, #2939).
- **Runtime And CI** — Reduced repeated provider probes and schema setup,
  restored required CI enforcement on dev, addressed stale security findings,
  and repaired frontend test and live-UAT regressions (#2834, #2836, #2837,
  #2847, #2848, #2849, #2854, #2822, #2911, #2924).

- **Release Candidate Repairs** — Excluded unexpected credential fields from
  persisted speech settings, restored missing extension role-play error copy,
  restored media artifact dictionaries used by full-account export, and
  prevented quadratic slash-command parsing on malformed multiline input.
- **API Container Packaging** — Include the local Personal Context core package
  required at startup and check local package imports while building the image.
- **Frontend Type Safety** — Repaired WebUI type errors and added a required
  nonincremental TypeScript check to the frontend CI gate.
- **Notification And Storage Follow-Ups** — Unread counts recover after account
  changes without displaying the previous account's data. Notification adapters
  preserve shared APIs, and web-clipper extension storage is checked under strict
  TypeScript while retaining callback and Promise compatibility.
- **DSR Preview Coverage** — Query only requested data categories and report
  unavailable embedding counts instead of zero or partial totals. Failed coverage
  prevents intake records from storing a misleading preview.
- **RAG Hook Validation** — Keep the search input ref in its owning component,
  preserving focus behavior while clearing the search-state refs diagnostic cluster.

### Upgrade And Release Readiness

- Repository entries for 0.1.39–0.1.41 describe development rollups, not proof
  of distribution publication. At candidate preparation, GitHub's latest
  release and GHCR app `latest` were 0.1.38, while public PyPI listed 0.1.32.
  Verify the installed artifact's version and digest before selecting a
  migration or rollback baseline.
- Back up databases, uploaded content, and configuration before upgrading. The
  accumulated release train changes authentication, conversation, notes-sync,
  personal-context, presentation, and webhook schemas. Rollback must restore a
  compatible data snapshot; do not assume binary-only downgrade is safe. See
  `Docs/Deployment/Production_Reference_Deployment.md` and
  `Docs/Admin_Webhooks_Migration_Runbook.md`.
- Standalone HTML presentation generation remains disabled by default. Follow
  `Docs/Deployment/Standalone_HTML_Presentations.md` before enabling it;
  downloaded HTML may execute JavaScript when opened outside tldw.
- Candidate preparation is not release certification: final-head CI and the
  open release-readiness dependencies are tracked in TASK-13013.3 and
  `Docs/superpowers/plans/2026-09-10-pr2761-release-refresh-plan.md`.

### Licensing

- The tagged source release contains protected frontend source under PolyForm
  Perimeter 1.0.1. Its release-specific Countdown grant adds
  `AGPL-3.0-only` as an additional option beginning
  `2028-09-10T12:00:00Z`; see `LICENSES/releases/0.1.42/`.
- No WebUI, Admin UI, shared UI, or extension binary is published in this
  release. PyPI and the `app`, `worker`, and `audio-worker` images remain
  server-only and GPL-3.0-only.


## [0.1.41] - 2026-07-16

> Rollup coverage: this entry covers the frozen `dev` release train after
> `0.1.40` through PR #2744. It includes PRs #2600, #2609, #2611, #2626,
> #2629, #2633, #2701, #2703, #2704, #2705, #2706, #2707, #2708, #2709,
> #2710, #2711, #2712, #2713, #2714, #2715, #2716, #2717, #2718, #2719,
> #2725, #2726, #2728, #2729, #2730, #2731, #2732, #2739, #2740, #2741,
> #2742, #2743, and #2744.

### Added

- **Research And Source-Grounded Learning** — Added source-grounded spaced
  repetition and advanced quiz controls, Paperless source review/saved-view
  workflows, Research Workspace source discovery and PDF handoff foundations,
  beginner UAT coverage, workspace status rails, and decision/reconciliation
  records for the current research experience.
- **Skills And Service Prompt Foundations** — Added Skills MCP catalog
  rendering, render-tool binding, UX and extension parity, Skills UAT quality
  gates, and the reviewed groundwork for user-customizable service prompts.
- **Operations And Briefing Workflows** — Added Jobs admission/operations
  extraction and hardened the Watchlists briefing contract across backend and
  shared product surfaces.

### Changed

- **Release Metadata** — Bumped package, FastAPI, README, release-note, and
  MkDocs metadata to `0.1.41` for the frozen release from `dev` into `main`.
- **Authentication And Request Recovery** — Improved single-user API-key
  device persistence, media auth refresh behavior, metadata-only ingestion
  guards, and stale-session recovery after WebUI relaunch.
- **Local Provider Egress Policy** — Centralized checked outbound access for
  configured local providers and public custom OpenAI-compatible adapters.
- **Published Documentation** — Made the curated public documentation refresh
  deterministic, repaired the inherited broken-link baseline, and restored
  zero-warning strict MkDocs validation in pull-request and deployment CI.

### Fixed

- **Quick Ingest Reliability** — Fixed advanced transport without a persisted
  server URL, default/render-loop behavior, preset provider selection, and E2E
  analysis-provider guards.
- **Frontend And Audio Regressions** — Fixed extension launch/cancellation
  races, Parakeet ONNX feature configuration, Chatbooks post-merge UAT issues,
  frontend CodeQL alerts, and related review regressions.
- **Research And Skills Hardening** — Closed review, cancellation, discovery,
  rendering, extension-parity, and release-readiness gaps found across the
  Research Workspace and Skills release train.

### Removed


## [0.1.40] - 2026-07-10

> Rollup coverage: this entry covers current `dev` work queued for `main`
> after the `0.1.39` release metadata. It includes PRs #2688, #2694,
> #2696, #2697, #2698, #2699, and #2700.

### Added

- **Chatbooks Full-Account Backup And Restore** — Added an explicit full
  user-account backup contract and WebUI/extension Backup all flow, including
  account inventory scope preview, media records, derived media data, bundled
  tldw-stored account file artifacts, embeddings, redacted inventory summaries,
  OpenWebUI import-scope hydration reuse, and post-write verification metadata.
- **Chat Document Processing** — Added chat document upload processing choices,
  queue replay support, sidepanel/WebUI handoff plumbing, backend preflight
  contracts, and client/service tests for document-aware chat sends.
- **Design Link Docs And Quiz Follow-Through** — Added generated design-link
  docs for key product areas and carried the advanced quiz generation controls
  and review hardening into the release train.

### Changed

- **Release Metadata** — Bumped package, FastAPI, README, and MkDocs metadata
  to `0.1.40` for the next patch release from `dev` into `main`.
- **Chatbooks Export Compatibility** — Changed omitted `content_selections` and
  `content_selections: {}` to mean full user-account export. Non-empty
  `content_selections` objects are explicit allowlists, and zero-item allowlists
  are rejected instead of producing empty backups.
- **Chatbook Import Defaults** — Chatbook archive import now restores restorable
  archive media data, embeddings, prompts, evaluations, generated documents,
  and stored account artifacts by default. OpenWebUI imports still preserve
  attachment references first and use the separate hydration workflow for
  copied files.

### Fixed

- **Release And CI Follow-Ups** — Fixed Guardian notification timestamp
  handling, visual identity ZIP unsafe-path detection on Windows, legacy audio
  WebSocket config handling, macOS PyAudio CI setup, and sandbox concurrency
  test stabilization.
- **CodeQL And Security Hardening** — Hardened current CodeQL alert paths on
  `dev`, including parser, storage, sandbox snapshot, auth/email, moderation,
  and filesystem validation edges.
- **Chatbooks And Media Ingest UX** — Directed Chatbooks Settings copy and
  navigation to Chatbooks Backup & Import while keeping Settings as an entry
  point, and fixed YouTube/media ingest worker startup route defaults and
  capability reporting.

### Removed


## [0.1.39] - 2026-07-09

> Rollup coverage: this entry covers current `dev` work queued for `main`
> after the `0.1.38` corrective release. It includes PRs #2577, #2658, #2678,
> #2679, #2680, #2681, #2682, #2683, #2684, #2685, #2686, #2687, #2689,
> #2691, and the release-review fixes in PR #2692.

### Added

- **Character Expressions And Emotes** — Added character expression image
  editing, custom state support, emote directive parsing, streamed emote
  metadata, sidepanel/chat rendering, history recovery, and onboarding nudges.
- **Cooking Recipe Cards** — Added the cooking recipe MCP module/tool, recipe
  card parsing, WebUI rendering, timer validation, and review hardening.
- **TTS Voice Preview And Audio Protocol V1** — Added TTS settings voice
  preview, strict audio stream protocol parsing, chat/transcription protocol
  enforcement, server dictation protocol frames, and extension STT migration.
- **Advanced Quiz Generation** — Added planned quiz generation schemas, exact
  question-plan generation, mix controls, and plan validation hardening.

### Changed

- **Release Metadata** — Bumped package, FastAPI, README, and MkDocs metadata
  to `0.1.39` for the next patch release from `dev` into `main`.
- **Settings And Chat UX** — Split settings information architecture, hardened
  settings navigation/recovery flows, added chat backdrop transparency controls,
  and refreshed settings review follow-ups.

### Fixed

- **Release And CI Follow-Ups** — Stabilized chat cockpit smoke/real-server
  checks, OpenAPI fingerprints, mobile cockpit targets, restore-control
  actionability, and Docker MCP package inclusion for release gates.
- **Frontend Review Hardening** — Fixed missing analysis-provider feedback,
  expression-image validation visibility, recipe serving math, TTS preview
  review feedback, locale coverage, nullable/primitive guards, and persona
  settings write races.
- **Backend Hardening** — Fixed PDF/EPUB ingest error handling, AuthNZ
  PostgreSQL password history migration, notification payload timestamp
  mutation, and audio protocol review issues.

### Removed


## [0.1.38] - 2026-07-06

> Corrective release: this patch follows the `0.1.37` release after publishing
> failed in CI. It keeps the release flow as `dev` into `main`, carries the
> current `dev` release train forward, and includes the release-publishing
> workflow fixes needed for PyPI and container publishing.

### Changed

- **Release Metadata** — Bumped package, FastAPI, README, and MkDocs metadata
  to `0.1.38` for the corrective release from `dev` into `main`.
- **Docker Release Publishing** — Changed the Docker release workflow to publish
  only to GitHub Container Registry and removed the Docker Hub login path.
- **WebUI UAT Follow-Ups** — Included the current `dev` branch work queued for
  release, including PR #2676 and its WebUI UAT response handling, provider
  labeling, worldbooks stability, timeout, toast, and chat test coverage.

### Fixed

- **PyPI Release Gate** — Installed PortAudio before development dependencies
  in the PyPI publish gate so PyAudio can build on hosted Linux runners.
- **API Docs Discovery Gate** — Restored the legacy chatbooks documentation
  discovery mapping expected by onboarding docs coverage.


## [0.1.37] - 2026-07-05

> Rollup coverage: this entry covers the research workspace media-output work
> and follow-up `dev` work queued for `main` after the `0.1.36` corrective
> release. It includes PRs #2657, #2659, #2661, #2662, #2663, #2664, #2665,
> #2666, #2667, #2668, #2669, #2670, #2671, #2673, #2674, and #2675, plus the
> follow-up `dev` merge in PR #2656 and release-review hardening in PR #2672.

### Added

- **Research Workspace Media Outputs** — Added research workspace media
  capabilities, output job APIs, background worker startup contracts,
  persisted output artifacts, infographic generation, video overview
  generation, frontend client contracts, and rendered media-output surfaces.
- **Research Workspace Agent Tasks** — Added agent-task entry points from Chat
  and Studio, persisted ACP run results as workspace artifacts, preserved task
  context, connected discovery loops, and expanded NotebookLM-style workspace
  parity coverage.
- **Web Scraping Runtime Boundary** — Added runtime request/response contracts,
  policy adapters, central fetch adapter wiring, viewport validation, article
  fetch egress pinning, and focused runtime contract coverage for the phase 2
  scraping boundary.

### Changed

- **Release Metadata** — Bumped package, FastAPI, README, and MkDocs metadata
  to `0.1.37` for the next patch release from `main`.
- **Release And Backlog Hygiene** — Recorded release-task closeout, cleaned up
  completed MCP setup bookkeeping, made active Backlog task ids unique, and
  kept the release branch synchronized with the latest `dev` follow-ups.

### Fixed

- **Research Output Hardening** — Hardened research output owner isolation,
  status lookup failures, worker error handling, artifact persistence, context
  excerpts, PNG byte validation, and encoded/embedded/delimited output metadata
  path rejection.
- **Research Workspace Readiness** — Fixed media readiness blockers, smoke-test
  blockers, header sanity coverage, unhydrated Studio artifact access, web
  clipper handoff id validation, and malformed Deep Research provenance imports.
- **MCP First-Run Discovery** — Fixed setup wizard router test context,
  duplicate task ids, discovery response parsing, and the end-to-end MCP
  discovery validation path.
- **Provider And UI Follow-Ups** — Fixed provider-prefixed llama model ids,
  default egress port coverage for `8080`, chat system prompt modal editing,
  dark-theme visual fidelity, and Chatbooks dark-theme visual coverage.
- **Web Scraping Runtime Review Hardening** — Replaced generic fetch validation
  errors with project-specific errors, added the missing fetch adapter
  docstring, wrapped overlong response fallback formatting, and bounded imported
  source lineage ids.

### Removed


## [0.1.36] - 2026-07-05

> Corrective release: this patch supersedes `0.1.35` after the release merge
> landed on `main` before the branch topology was synced back. It keeps `main`
> as the release branch, keeps `dev` as the forward working branch, and includes
> PR #2653 plus the dev/main sync repair.

### Added

- **MCP External Resource Parity** — Added external MCP resource discovery and
  read parity through redacted `external://` resource URIs, profile-aware grant
  checks, stdio/websocket resource list/read support, and gateway bootstrap
  wiring for external runtime resource access.

### Changed

- **Corrective Release Metadata** — Bumped package, FastAPI, README, and MkDocs
  metadata to `0.1.36` so PyPI/main-branch publishing can produce a clean patch
  release after the `0.1.35` branch mistake.

### Fixed

- **Branch Topology Repair** — Synced the `0.1.35` main release merge back into
  `dev`, preserving the dev-only MCP resource work while making `main` an
  ancestor of `dev` again.

### Removed


## [0.1.35] - 2026-07-03

> Rollup coverage: this entry covers current `dev` work that landed after the
> `0.1.34` release-prep metadata through PR #2654, plus current release-branch
> follow-ups and main-only cleanup PR #2624. It includes PRs #2060, #2061,
> #2062, #2418, #2422, #2527, #2530, #2574, #2582, #2583, #2584, #2586,
> #2587, #2588, #2589, #2591, #2593, #2594, #2595, #2597, #2598, #2601,
> #2602, #2603, #2604, #2615, #2616, #2617, #2619, #2620, #2621, #2624,
> #2631, #2632, #2634, #2635, #2636, #2637, #2638, #2639, #2640, #2641,
> #2642, #2643, #2644, #2645, #2646, #2647, #2648, #2649, #2650, #2652,
> and #2654.

### Added

- **Visual Identity Expression Packs** — Added visual identity repository
  foundations, storage validation, ZIP import jobs, activation service support,
  API endpoints, frontend client utilities, chat metadata integration, pack
  management UI, generated-file provenance bridging, and visual identity
  casting resolver APIs/overrides.
- **MCP Docs Source Synchronization** — Added MCP docs source sync settings,
  local/URL docs source registries, approved URL source tracking, URL and local
  page sync tooling, and host-boundary/query URL regression coverage.
- **Research Workspace And Release Publishing Hooks** — Added research
  workspace source ingest failure-code exposure and backend PyPI auto-publish
  workflow wiring for main-branch version releases.
- **Workspace, Setup, And MCP Expansion** — Added the Chat Workspace live flow,
  WebUI setup handoff, first-run MCP tool-pack onboarding, RAG MCP module, MCP
  docs source discovery, Research Workspace share/UAT/NotebookLM parity, and
  expanded API/WebUI/extension documentation.
- **Release Gate And Test Quality Coverage** — Added test-quality triage
  scanning, singleton/lifecycle isolation guards, env-absent and minimal-startup
  smoke coverage, OpenAPI drift checks, contract/property test expansions, and
  sandbox-capable UAT documentation.

### Changed

- **Documentation And Provider Surface Cleanup** — Split published docs into
  user and developer wiki entry points and fixed llama.cpp provider alias
  handling for character chat.
- **CI And Dependency Maintenance** — Updated Docker publishing actions,
  repaired AuthNZ multi-user load-test fixtures, synced `USER_DB_BASE_DIR`
  reset behavior into core settings, and unquarantined the
  TTS_NEW/Embeddings/Character_Chat_NEW suites after green validation.
- **Visual Identity Review Hardening** — Hardened visual identity storage,
  idempotency, source-context detection, provenance validation/replay, override
  version fallback, and frontend TypeScript baseline behavior.
- **Release Operations And Cleanup** — Recorded VZ prepared-host evidence and
  cleanup, external docs hosting, Pages artifact path fixes, ACP caveat
  reconciliation, a Jobs backend parity slice, and main-branch cleanup for
  tracked `node_modules` symlinks.

### Fixed

- **MCP Docs Source Privacy And Consistency** — Fixed docs source import failure
  cleanup, source document counts, local tombstone bounds, redirected URL source
  reconciliation/retargeting, tombstoned docs lookup filtering, acquisition
  privacy redaction, and URL acquisition privacy review findings.
- **Post-PR 2571 CI Follow-Ups** — Fixed Guardian generic notification logging
  so synthetic `ts` metadata is added only to the sanitized recorded copy, and
  retargeted the stale theme-toggle UX smoke assertion from the specialized
  chat route to a current shared-shell route.
- **Research Workspace Source Worker** — Fixed workspace source ingest
  failure-code exposure for the current research workspace source-worker path.
- **Input, Auth, And Network Hardening** — Hardened audio transcription input
  handling, the Parakeet ONNX STT path, WebUI runtime-auth persistence across
  hard reloads, integrations outbound egress policy, cross-origin redirect
  credential stripping, and related PR #2604/#2619 review follow-ups.
- **Workspace, Audio, ACP, VZ, And PostgreSQL Stability** — Fixed audio
  briefing/artifact validation, Research Workspace generated artifact and share
  flows, ACP reconnect broadcaster cleanup, mismatched VZ guest-agent handling,
  prepared-host validation evidence, and PostgreSQL setup self-verify timestamp
  timezones.
- **Release Branch Review And CI Follow-Ups** — Rebased release prep onto
  current `dev`, kept PyPI publishing fail-closed and test-gated, moved visual
  identity idempotency workflow decisions into the service layer, repaired
  Visual Identity preview/refresh/accessibility follow-ups, stabilized sandbox
  stale-claim capacity checks, and carried main's tracked `node_modules` cleanup
  into the release branch.

### Removed

- Removed the stale test-quarantine mechanism for the previously quarantined
  TTS_NEW, Embeddings, and Character_Chat_NEW suites.
- Removed tracked `node_modules` symlinks from frontend package trees so
  generated dependency links are no longer part of the release diff.


## [0.1.34] - 2026-07-02

> Rollup coverage: this entry covers current `dev` work that landed after the
> `0.1.33` release-prep metadata through PR #2579 plus the PR #2571
> release-stabilization commits. It includes PRs #2570, #2573, #2575, #2576,
> #2565, #2578, #2316, and #2579, along with the post-PR #2567/#2568 review
> follow-ups and current-main/PR #2571 CodeQL alert cleanup.

### Added

- **PR 2568 Follow-Up Coverage** — Added Backlog records and focused
  regression coverage for Jobs event-filter SQL helpers, public metrics-label
  hashing, frontend auth persistence, and the `mcp-unified` PEP 561
  `py.typed` marker/package-data contract.
- **Standalone MCP Docs Corpus And Acquisition** — Added the `mcp-unified`
  docs package boundary, SQLite corpus store, local/HTML/Markdown importers,
  retrieval context helpers, Context7-compatible MCP tool provider/module
  registration, URL source policy, URL fetching/extraction/acquisition service,
  and standalone docs server mounting.
- **Workspace Defaults, Chat Focus, And Testing Audit Coverage** — Added
  workspace default-assistant state, WebUI settings surfaces, persona-default
  application for Chat Workspace startup, true fullscreen chat focus mode, a
  testing implementation audit, visible quarantine policy coverage, frontend
  coverage summaries, storage/rate-limit/error-path/fuzz regression suites, and
  a non-gating nightly performance workflow.

### Changed

- **Jobs, WebSearch, And Auth Persistence Cleanup** — Moved Jobs event-filter
  SQL construction behind DB management helpers, replaced WebSearch diagnostic
  `print()` calls with structured Loguru logging, clarified Google parser debug
  formatting, and restored browser persistence for manually entered API keys
  and bearer tokens while preserving environment-provided auth precedence.
- **CodeQL Suppression Hygiene** — Updated validated path/auth/download/sync
  suppressions to current LGTM-compatible CodeQL suppression comments with
  local rationale on the reviewed paths.
- **WebUI Chat And Frontend/Extension Hardening** — Reworked character and
  assistant selection, character greeting picking, Playground chat
  rail/cockpit layout, character-route state refresh, background-session
  storage, request history redaction, token refresh, absolute-URL/CSP guards,
  and browser-storage shims.
- **Release CI Gate Stabilization** — Aligned release helper/docs contracts,
  responsive parity guards, pytest shard/quarantine behavior, local CI
  `pytest-asyncio` loading, playground a11y mocks, stale UX smoke assertions,
  and CodeQL suppression syntax/rationale with the current release gate
  behavior.

### Fixed

- **PR 2567/2568 Review Follow-Ups** — Addressed review findings for DB-layer
  ownership, missing helper/class docstrings, pytest unit markers, metrics tests
  using public label normalization, WebSearch logging ambiguity, frontend auth
  reload behavior, and the `mcp-unified` typed-marker package-data mismatch.
- **WebUI Chat, Character, And Workspace Regressions** — Fixed llama.cpp
  provider discovery and single-user auth bootstrap, character avatar/greeting
  behavior, chat rail spacing and mobile overlap, character chat reset on
  tracked-character changes, route-switch refresh regressions, fullscreen chat
  focus behavior, Knowledge QA smoke auth, and workspace assistant-default
  effective-state handling.
- **Frontend/Extension Security And Reliability Findings** — Fixed credential
  persistence in request history, source-anchor URL handling, extension upload
  credential allowlisting, MV3 background session persistence, abort/stream
  lifecycle cleanup, chat POST retry behavior, audio/TTS playback cleanup,
  voice backpressure/watchdog handling, and character card import/export size
  caps.
- **MCP Docs, Monitoring, And Release Gate Findings** — Fixed docs URL policy
  fail-closed host handling, ambiguous/numeric host rejection, matched-rule
  redaction, query-preserving fetch requests without result leakage, TLS 1.2
  minimums for HTTPS acquisition, Guardian notification timestamp mutation, and
  stale PR #2571 CodeQL/code-scanning alert state.

### Removed

- Removed stray WebSearch parser diagnostic `print()` calls from the current
  release line.
- Removed the stale WebUI auth stack, dead extension routes tree, redundant chat
  sidebar rail control, and obsolete release-gate assumptions that no longer
  matched the current UI.


## [0.1.33] - 2026-07-01

> Rollup coverage: this entry covers work that landed after the `0.1.32`
> metadata update (`61d5c8f0da`, 2026-06-28) through PR #2557. It includes the
> post-`0.1.32` dev/main integration follow-ups, PR #1982 merge stabilization,
> and PRs #2517, #2528, #2427, #2540, #2541, #2436, #2546, #2547, #2550,
> #2551, #2549, #2548, #2553, #2326, #2555, and #2552.

### Added

- **Fish Audio S2 And TTS Workflow Support** — Added the commercial Fish Audio
  S2 backend, registry and adapter wiring, voice metadata resolution, managed
  reference imports, contract fixes, and setup documentation.
- **Explainer Workspace And Export Flows** — Added the Explainer Workspace
  persistence API, expansion jobs, grounding evidence snapshots, chatbook
  export/import, UI surfaces, verification coverage, and follow-up hardening.
- **MCP, Skills, And Package Gateway Readiness** — Added Skills runtime
  metadata, MCP recovery/readiness metadata, explicit opt-in handling for risky
  MCP modules, package-gateway status expansion, and standalone profile
  discovery documentation.

### Changed

- **Chunking And Moderation Internals** — Refactored `process_text` through
  shared preparation, option-resolution, dispatch, finalization, and wrapper
  helpers, and moved moderation policy assembly behind compiler abstractions
  while preserving parser and service behavior.
- **Design-System Release Polish** — Migrated ACP readiness labels, Audio
  Studio alerts, and TTS alerts onto shared design-system states, and recorded
  residual MCP UX design/readiness posture for the release train.
- **Release Documentation And Packaging Posture** — Collapsed additional README
  sections, removed stale root implementation-plan files, clarified MCP
  embedded/package paths and Docker path status, and moved VCS extras/manual
  backend dependencies into explicit manual-install documentation.

### Fixed

- **PR 1982 And PR 2557 CI Stabilization** — Fixed post-merge pre-commit
  issues, MkDocs deploy verification, full-suite shard coverage mapping,
  grouped CI failures, package/manual-OCR backend extras alignment,
  points-transformers backend requirements, and a circuit-breaker lease-expiry
  flake.
- **Workflow Review Follow-Ups** — Addressed onboarding docs review feedback,
  Writing annotations UAT polish, Skills export metadata feedback, MCP residual
  UX review findings, MCP status/run-command authz coverage, and TTS/Fish S2
  review follow-ups.
- **Runtime And Product Hardening** — Hardened watchlist template seeding, chat
  cockpit real-server layout seeding, explainer grounding/expansion/job answer
  handling, and chunking/moderation regression paths.

### Removed

- Removed obsolete root implementation-plan files and the stale Flashcards UX
  fix list from the release branch.


## [0.1.32] - 2026-06-28

> Rollup coverage: this entry covers the 1,175 PR-numbered merge/squash
> commits present on `dev` after the `0.1.31` changelog push
> (`42d9c31b0b`, 2026-04-19) through PR #2544. That includes older
> backfilled branch merges (#861, #961, #971, #1072), the main
> post-release branch sequence from PR #1101 onward, and the 254 merged
> `dev` PRs from #2256 through #2544 added during this release-prep pass.

### Added

- **Sandbox, MCP Gateway, And Native CodeGraph Expansion** — Added the
  VZ Linux real-execution stack, helper lifecycle management, operator image
  store, runtime capability inventories, network-policy admission metadata,
  cleanup/recovery contracts, native CodeGraph extractors and indexing modes,
  and the staged MCP Unified package/gateway/external-runtime architecture with
  profile presets, catalog loading, stdio transports, CLI support, admin
  configuration, standalone extras, and release-readiness gates.
- **Research, Knowledge, And Study Workflow Expansion** — Added the Chat
  Workspace WebUI, research-workspace service capabilities and migration
  status flows, Deep Research literature launch and bundle import/return
  handoffs, flashcards extension capture/generation/review/template workflows,
  flashcard hierarchy/dashboard/session-history surfaces, notes folder/source
  closeouts, quick-ingest validation/offline-progress/result handoffs, and
  study-suggestion product-state coverage.
- **Onboarding, Provider, And Runtime Admin Surfaces** — Added public
  onboarding profile helpers, local-model/confidence/recovery flows,
  setup-readiness closeouts, `llama.cpp` admin configuration and model
  inventory diagnostics, provider-key settings, persona/character-card
  documentation, companion-home shortcuts, and ACP/Codex workspace diagnostics.
- **MCP, Workspace, And Skills Operations Expansion** — Added MCP filesystem
  edit/diff/glob/grep parity slices, permission-rule parsing and simulation,
  approval leases, session path grants, web fetch/search/research tools with
  caching/rate limits/citation metadata, tool-call hooks/reporting, prompt
  catalog support, notebook-safe tools, workspace container/runtime/membership
  contracts, server-backed Skills search/filter/dry-render/import review
  flows, seed overwrite confirmation, and version-aware Skills deletion.
- **Research, Scheduled Tasks, And Study Workflow Follow-Through** — Added
  scheduled-task API and frontend shells, results inbox/home surfacing,
  Research Workspace UAT certification and remediation, Deep Research
  literature/import/return handoffs, Notes task-backed to-do lists, Mermaid
  chat and artifact rendering, Chatterbox upstream parity, Audio Studio media
  ticket transport, and Writing Playground manuscript annotations.
- **Release, Packaging, And Local CI Tooling** — Added full-suite PR shard
  fanout, local CI runner targets and pre-push wiring, MCP Unified RC artifact
  and publish-readiness flows, MCP Unified trusted-publishing setup, backend
  PyPI artifact guards, and release package-content checks.

### Changed

- **Backend Architecture And API Contract Modularization** — Continued the
  router-group, dependency, response-envelope, pagination, storage-route,
  API-versioning, OpenAPI-contract, ChaChaNotes/persona delegation, worker
  lifecycle, and job/scheduler registration migrations so large modules now
  rely more heavily on explicit route groups, typed helpers, lifecycle
  inventories, and smaller package boundaries.
- **Design-System And WebUI UX Migration** — Migrated chat, playground,
  prompt studio, evaluations, flashcards, dictionaries, integrations, workflow
  editor, data tables, provider keys, monitoring/admin, and research-workspace
  states toward the shared design-system alert/status primitives, while
  rebaselining chat rails, sticky composer behavior, sidebar tools, first-run
  readiness, and visual QA expectations.
- Expanded ACP release-signoff evidence for permission denial, reconnect, and
  recovery paths with deterministic frontend hook coverage and a readiness
  addendum that separates automated evidence from live downstream-agent caveats.
- ACP release notes now explicitly limit downstream-agent support to
  protocol/runner validation unless operators configure and verify a real
  downstream ACP stdio agent plus required provider credentials. Binary
  detection for tools such as Claude Code or Codex is not, by itself, a
  live-agent create/prompt/cancel verification. (Issue #1504)
- Clarified the ACP release posture for retention and transcript redaction:
  session detail, events, and artifacts are authenticated operator
  drill-through surfaces rather than redacted transcript views; diagnostics and
  audit metadata are sanitized, but automatic transcript/artifact hard-delete
  retention is not yet a release-certified claim.
- **Design-System, Admin, And Product-State Migration** — Continued moving
  onboarding, Knowledge QA, Skills Manager, Scheduled Tasks, quiz, prompt
  studio, monitoring/admin, data-ops, billing, org/team, and study-suggestion
  surfaces onto shared design-system alert/status patterns with refreshed
  visual QA and state-label coverage.
- **Sandbox, ACP, And MCP Policy Evidence** — Expanded VZ Linux host evidence,
  disposable image-store clone flows, prepared-host/recovery/failure drill
  packets, operator-status ingestion, ACP support-safe summaries, custom-profile
  evidence contracts, live-agent caveat documentation, and conservative
  downstream-agent support guardrails.
- **Release Process And Documentation Posture** — Backfilled architecture,
  ADR, README diagram, resource-governance/security/database, MCP/ACP, and
  product-state tracker documentation so the release train has auditable
  implementation and operational context.

### Fixed

- **CI, Dependency, And Type-Check Reliability** — Hardened the PR validation
  stack with coverage-ratchet baselines, SBOM and package-build fixes,
  action/dependency updates, Playwright/browser gate stabilization, frontend
  TypeScript baseline reductions, full-suite flake remediation, pre-commit and
  CodeQL follow-ups, and targeted e2e-smoke/watchlists/playground route fixes.
- **Security, Auth, And Runtime Safety Hardening** — Tightened auth dependency
  aliases, permission guards, onboarding secret handling, provider URL
  validation, API-key/log redaction, MCP catalog validation, sandbox helper
  trust boundaries, SSRF/network-policy handling, Starlette CVE pins, and
  clear-text E2E auth CodeQL suppressions for test-only browser storage sinks.
- **Product Workflow Stabilization** — Fixed research-workspace migration and
  source readiness issues, flashcard import/review/re-rate handoffs, quick
  ingest routing and estimate behavior, chat response failure copy and
  persistent error banners, notes remediation follow-ups, Deep Research bundle
  import hardening, and duplicate workspace route registrations after the
  dev/main integration correction for PR #1982.
- **Backend Module Review Hardening** — Addressed review findings across ACP,
  agent orchestration, audit, AuthNZ, audio/audiobook, billing, chat,
  Chatbooks, Collections, Data Tables, Evaluations, External Sources,
  Flashcards, Governance, Ingestion, Infrastructure, LLM calls, Local LLM,
  Logging, Meetings, Metrics, Monitoring, Notes, Persona, PrivilegeMaps, RAG,
  Research, Reminders, Resource Governance, Sandbox, Scheduler, Security,
  Setup, Sharing, Slides, Storage, Streaming, StudyPacks, Sync, Telegram, TTS,
  Usage, Utils, Watchlists, WebClipper, and legacy WebSearch paths.
- **Frontend And UAT Reliability** — Stabilized chat, media, character modal,
  Knowledge QA, Mermaid artifact, Notes first-time UX, flashcard setup/review,
  Quick Ingest file-type handling, Docker WebUI auth bootstrap, WebUI auth
  persistence/recovery, MCP Hub setup recovery, and Research Workspace UAT
  follow-up flows.
- **Packaging, CI, And Runtime Compatibility** — Fixed PR shard coverage and
  stability issues, MCP standalone/TestPyPI artifact contents, MCP snapshot
  schema warnings, Search_and_Research package marker casing, Parakeet ONNX
  graph bundle loading, invalid PGVector metadata order handling, trailing slash
  media redirects, and package/runtime dependency readiness for release.

### Removed


## [0.1.31] - 2026-04-19

### Added

- **Onboarding, Artifact Profiling, And Scion Foundations** — Added branch-aware artifact profiles, a first-run assistant setup wizard with archetype templates, and Scion-inspired backend improvements spanning template handling, policy conditions, and request multiplexing. (PRs #1070, #1075, #1076)
- **Flashcard Templates And Study Suggestions v2** — Added flashcard templates and review orientation, plus deterministic v2 study-suggestion grounding with canonical topic keys, richer evidence metadata, lineage-aware reuse, review-session aggregates, and matching backend/frontend support. (PRs #1069, #1093)

### Changed

- **Audit-Driven UX Refresh Across Core Workspaces** — Notes, prompts, dictionaries, and World Books all received audit-driven UX follow-through covering labels, dialogs, disclosure, keyboard/help affordances, ARIA cleanup, remaining NNG issues, structural refactors, and cross-workspace search improvements. (PRs #1041, #1052, #1054, #1057, #1071, #1073, #1077)
- **Release Documentation And Review Artifacts** — Refreshed the README/version narrative and added review/remediation planning artifacts to support the broader audit and hardening wave. (PRs #1061, #1065, #1066)
- **Dependency And CI Baseline Refresh** — Updated GitHub Actions artifact/pages/codecov actions, refreshed regex and multiple Python dependency groups, moved the extension toolchain forward with a Vite bump, and lifted several backend/runtime package baselines including `langdetect`, `python-multipart`, and `opentelemetry-distro`. (PRs #1017, #1018, #1019, #1020, #1040, #1079, #1080, #1081, #1082, #1083, #1084, #1085, #1086)
- **Security, Isolation, And Runtime Contracts** — Tightened shared SQLite backend ownership, strict-audit durability, MCP unified workspace/persona isolation and concurrency handling, external server/media fallbacks, Docker packaging contracts, and ACP/storage-path safety. (PRs #1059, #1064, #1067, #1078)

### Fixed

- **Character, Persona, And Upload Reliability** — Remediated character full-stack findings, hardened persona archetype loading against malformed YAML, and improved duplicate-media upload feedback. (PRs #1056, #1068, #1088)
- **WebUI Stream, Abort, And Persistence Stability** — Stabilized WebUI auth/persistence notifications, surfaced chat stream timeout and abort failures correctly, and hardened abort handling plus ingest DB messaging. (PRs #1063, #1089, #1090)
- **Web Scraping Ingest Safety** — Closed out ingest review issues and hardened outbound web-scraping policy enforcement. (PRs #1058, #1095)
- **First-Run Assistant Follow-Through** — Addressed post-merge issues in the first-run assistant rollout after the initial wizard landed. (PRs #1087, #1091)
- **Wave Hardening For Bootstrap, Lifecycle, And Shutdown** — Completed wave-based hardening across data/bootstrap safety, character lifecycle and evaluations reliability, and final evaluations shutdown behavior. (PRs #1092, #1094, #1100)


## [0.1.30] - 2026-04-04

### Added

- **Evaluations Recipe Framework** — A recipe-driven evaluation system with manifests, run persistence, job worker integration, and reporting APIs. Includes guided retrieval tuning and RAG answer quality recipes, recipe-first UI flows with a guided launcher, and legacy evaluations tab fixes. Synthetic eval draft generation and shared review workflow added alongside browser and unit test coverage. (PR #942)
- **MCP Virtual CLI** — Phase-1 virtual CLI command runtime with workspace-bounded filesystem tools, governed `run` MCP tool, parser/registry/execution/presentation layers, approval-gated execution for governed chains, policy-aware discovery, nested idempotency propagation, spill-safe presentation, and integration test coverage across authz and path scoping. (PRs #939, #941)
- **Reference Manager Import/Sync** — Provider-neutral reference-manager connector contracts, storage, and Zotero integration. Zotero collection sources are exposed through the connectors API with import-mode scheduler and worker sync including dedupe, metadata-only tracking. (PR #940)
- **NotebookLM Presentation Style Catalog** — Built-in visual style catalog with resolver-backed metadata, prompt profiles, and reusable style packs. Reveal export rendering extended with namespaced style CSS and richer visual-block HTML. Presentation Studio gained a visual style picker, client metadata support, and built-in theme synchronization. (PR #935)
- **FTUE Audit** — Comprehensive first-time user experience audit addressing 41 issues across documentation, tooling, configuration, and frontend UX. Includes unified README entry points, `make help`/`make show-api-key` targets, restructured `.env.example`, improved onboarding error messages, Docker entrypoint auth-init failure handling, DATABASE_URL preflight checks, demo mode exit banners, and multi-user JWT setup guidance. (PRs #938, #944)
- **Evaluations Recipe Framework** — A recipe-driven evaluation system with manifests, run persistence, job worker integration, and reporting APIs. Includes guided retrieval tuning and RAG answer quality recipes, recipe-first UI flows with a guided launcher, and legacy evaluations tab fixes. Synthetic eval draft generation and shared review workflow added alongside browser and unit test coverage. (PR #942)
- **MCP Virtual CLI** — Phase-1 virtual CLI command runtime with workspace-bounded filesystem tools, governed `run` MCP tool, parser/registry/execution/presentation layers, approval-gated execution for governed chains, policy-aware discovery, nested idempotency propagation, spill-safe presentation, and integration test coverage across authz and path scoping. (PRs #939, #941)
- **Reference Manager Import/Sync** — Provider-neutral reference-manager connector contracts, storage, and Zotero integration. Zotero collection sources are exposed through the connectors API with import-mode scheduler and worker sync including dedupe, metadata-only tracking. (PR #940)
- **NotebookLM Presentation Style Catalog** — Built-in visual style catalog with resolver-backed metadata, prompt profiles, and reusable style packs. Reveal export rendering extended with namespaced style CSS and richer visual-block HTML. Presentation Studio gained a visual style picker, client metadata support, and built-in theme synchronization. (PR #935)
- **FTUE Audit** — Comprehensive first-time user experience audit addressing 41 issues across documentation, tooling, configuration, and frontend UX. Includes unified README entry points, `make help`/`make show-api-key` targets, restructured `.env.example`, improved onboarding error messages, Docker entrypoint auth-init failure handling, DATABASE_URL preflight checks, demo mode exit banners, and multi-user JWT setup guidance. (PRs #938, #944)
- **Speech / Audio FTUE Follow-through** — Added a TTS/STT first-time-user audit pass with broader onboarding, navigation, and setup-guidance improvements across the speech entry points. (PR #983)
- **Deferred FTUE and Workspace Handoffs** — Added follow-up tutorials, JSON export affordances, Quick Ingest result CTAs into Knowledge and Workspace, recently-ingested document auto-open behavior, and "Open in Workspace" handoffs from knowledge sources. (PRs #984, #1007)
- **MCP Hub / Media / Quiz Phase 2 UX** — Added Joyride-guided onboarding for MCP Hub and quizzes, richer empty states and retry guidance for MCP Hub and Media Library, connected quiz orientation improvements, and extension sidepanel deep links into Media Library and Quizzes. (PRs #993, #997, #998)
- **Writing Suite Phase 1** — Added manuscript database tables, CRUD/FTS helpers, REST API endpoints and schemas, TipTap-backed writing editor surfaces, manuscript tree and focus mode, drag-and-drop reorder, and review-driven hardening across the writing stack. (PR #995)
- **Container Snapshot Publishing and Lifecycle Docs** — Added GHCR main snapshot publishing for the app and UI images, a single roll-up `container-build-check` summary job, and first-class container image lifecycle documentation. (PRs #996, #1006)
- **FTUE / FTUX Expansion** — First-time user improvements broadened across onboarding, LLM connection, chat and watchlist journeys, realtime and BYOK setup, extension notification flows, media and review surfaces, MCP Hub, moderation, quiz, and a larger flashcards-first experience with new tutorials, empty states, and UX polish. (PRs #948, #950, #951, #953, #954, #963, #965, #969, #973, #977, #981, #982)
- **Study Packs Phase 1** — Added a new study-pack pipeline spanning backend generation, provenance, source resolution, jobs-worker execution, API schemas/endpoints, and shared UI creation, remediation, and handoff flows with broad automated coverage. (PR #978)
- **Flashcards Workflow Expansion** — Added workspace deck preview support, global tag suggestions, deck references in the create drawer, richer create/review/import flows, and related study-assistant follow-through across backend and shared UI surfaces. (PRs #974, #975, #979)
- **Watchlist Alert Rules** — Added a watchlist alert-rules engine, database layer, and API support for user-defined run and feed notifications. (PR #970)
- **Coordinated App Shutdown** — Added coordinated application shutdown flow support to improve lifecycle cleanup and service teardown behavior. (PR #945)
- **MCP Virtual CLI Phase 2** — Extended the governed MCP virtual CLI beyond the initial runtime with deeper policy/runtime integration, safer command execution flows, and additional UX and test hardening for workspace-bounded command handling. (PRs #946, #962)

### Changed

- Chat mood badge hidden by default across shared WebUI and extension chat surfaces, with one-time legacy preference migration and preserved user opt-in. (PR #943)
- Workspace scope now forwarded when saving chat knowledge; voice-unavailable reason propagated through PlaygroundForm. (PR #943)
- Chat mood badge hidden by default across shared WebUI and extension chat surfaces, with one-time legacy preference migration and preserved user opt-in. (PR #943)
- Workspace scope now forwarded when saving chat knowledge; voice-unavailable reason propagated through PlaygroundForm. (PR #943)
- Settings internals were further decomposed by extracting the growing Settings page into smaller components, reducing page-level coupling while keeping the version line at `0.1.30`. (PR #994)
- Settings and notifications management moved further toward task-oriented configuration with tabbed Settings navigation, stronger extension notification subscription wiring, cleaner notification count/preference handling, and improved route parity across shared UI entry points. (PRs #968, #969)
- AuthNZ admin CLI maintenance was tightened with clearer module-level documentation expectations and dedicated regression coverage for create/reset-admin command docs. (PR #976)
- Admin, operator, and production-readiness surfaces continued to harden through follow-up infrastructure work in the admin UI stack. (PR #934)

### Fixed

- Evaluations recipe framework hardened with 50 review-feedback fixes: Pydantic-typed recipe endpoints, worker readiness gating before enqueue, custom `RecipeEnqueueError` exception, sanitized error metadata, `managed_media_database` context manager for worker sessions, `owner_user_id` enforcement on `get_run()`, pre-validated `build_reuse_hash`, DB-level reuse-hash lookup, `ConfidenceSummary.model_validate` fallback, field-specific weight validation errors, CLI JSON shape validation, non-retryable `fts` mode error, `RecipeNotFoundError` custom exception, dict-backed document normalization in RAG pipeline, parameterized Loguru logging, and comprehensive recipe logic fixes across retrieval tuning, answer quality, embeddings, and summarization recipes. (PR #942 review follow-ups)
- FTUE v2 residual issues: Docker entrypoint now exits on auth init failure, DATABASE_URL TCP connectivity preflight added, demo mode crash guard for missing `DemoModeProvider`, and clearer configuration guidance across Docker and local installs. (PR #944)
- MCP virtual CLI review feedback addressed: preflight validation, filesystem module registration, command runtime path scope tests, and idempotency propagation fixes. (PR #941 review follow-ups)
- Addressed post-review regressions across notifications, snoozed-state handling, persona buddy follow-ups, flashcard onboarding, and FTUE onboarding/realtime/watchlist flows so the new user journey and notification surfaces behave consistently across the web app and extension. (PRs #965, #966, #972, #973, #982)

## [0.1.29] 2026-03-29
### Added

- Shared workspace cloning and "Shared With Me" flows, backed by new sharing APIs, privilege-aware workspace sharing rules, and clone-service support. (PR #903)
- ACP workspaces gained workspace discovery and health services for workspace-entity orchestration surfaces. (PR #912)
- Deep Research now includes jobs-backed run persistence, provider-backed collection/synthesis, replayable SSE progress, checkpoint review, chat handoff and follow-up flows, and workflow launch/wait/bundle steps. (PR #831)
- MCP Hub governance pack management expanded with source distribution, trust policy and signer provenance/diagnostics, hosted staging/production overlays, and route parity across shared UI, the web app, and extension settings. (PRs #917, #922, #933)
- Companion/Home and integrations management grew with a customizable Companion Home dashboard, notifications surfaces, shared integrations and scheduled-task management, and workspace installation registry syncing. (PRs #920, #925, #926)
- The audio stack gained KittenTTS provider support, curated `kitten_tts` bundle profiles, shared admin audio installer routes/panel, and `pocket_tts_cpp` adapter/runtime/installer support. Audio setup docs and scripts were also migrated from `huggingface-cli` to `hf`. (PRs #918, #919, #921, #923, #931)
- Telegram bot AuthNZ/governance support now includes permission foundations, admin configuration APIs, webhook intake/deduplication, linked-actor mapping, scoped execution identities, and exact-scope approval callbacks. (PR #924)
- Reference-guided image generation for `POST /api/v1/files/create` image artifacts via `payload.reference_file_id`, including managed reference-image discovery through `GET /api/v1/files/reference-images`, backend `image_reference_input` capability metadata, documented Model Studio support for eligible reference-image model families, and Playground modal support for selecting one managed reference image as the request source.

### Changed

- Media DB v2 advanced through the phase-1 and stage-1 caller-first migrations, splitting the monolith into repository/runtime/schema modules, rebinding callers to the new API surface, tightening request-scope isolation, and expanding read-contract coverage. (PRs #911, #930, #925)
- Quick Ingest audio configuration now uses structured language selection and backend-driven transcription model dropdowns, and the web UI also gained audio input source switching. (direct dev merges)
- Knowledge QA and related workspace/chat flows were hardened with a wider desktop workspace, media retrieval fallback coverage, workspace study material ownership, flashcard visibility enforcement, and stricter voice-conversation capability contracts. (direct dev merges and PR #933 follow-ups)
- Admin and operator surfaces were overhauled with production-readiness and incident-management follow-through across dashboard, AI overview, budgets, compliance, monitoring, invitations, registration codes, webhooks, usage, and voice-command tooling. (PR #932)

### Fixed

- Embeddings jobs workers now normalize legacy chunk types instead of failing queued work. (PR #914)
- Sharing, research, governance-pack trust, Telegram approvals/webhooks, companion routing, MCP Hub navigation, and admin audio installer follow-ups received post-review stability fixes. (PRs #903, #831, #922, #924, #926, #933)
- `pocket_tts_cpp`, KittenTTS bundle verification, quick ingest language-state handling, quickstart same-origin hydration/browser config, and Media DB v2 delete/review regressions were addressed in post-merge hardening. (PRs #919, #921, #923, #930, #931 and direct follow-ups)
- CI and repo hygiene were tightened with frontend/browser gate fixes, isolated workspace installation repo tests, OSS/private boundary enforcement, and GitHub Actions dependency bumps for `docker/login-action`, `docker/setup-buildx-action`, and `dependency-review-action`. (PRs #843, #900, #901, #925 and related follow-ups)
- Resolved FTUX follow-up issues across MCP Hub routing/confirmation flows, media-library dead ends and search help, quiz mobile labels and empty-reset behavior, companion deep links, `window.open` safety, notification duration, and tutorial dispatch/timing behavior. (PRs #993, #997, #998)
- Hardened document-ingest and workspace handoff flows by fixing `keep_original_file` behavior for HTML and document types, centralizing doc-type constants, preventing process-only temp-file leaks, and improving missing-original-file recovery messaging. (PR #1007)
- Hardened manuscripts and writing review follow-ups with optimistic locking for reorder operations, corrected word-count propagation metadata, safer state selection, and broader security/sync/null-guard fixes across the new writing stack. (PR #995)
- Completed the GHCR/container follow-through with workflow safety fixes, provenance pinning, admin-monitoring null-safety cleanup, and clearer container build roll-up behavior. (PRs #996, #1006)
- Addressed post-review regressions across notifications, snoozed-state handling, persona buddy follow-ups, flashcard onboarding, and FTUE onboarding/realtime/watchlist flows so the new user journey and notification surfaces behave consistently across the web app and extension. (PRs #965, #966, #972, #973, #982)

## Backfill: merged on `main` before `dev` sync

> Changelog sync note: these entries document scope already merged on `main` via PR #910. They are retained here for history until `dev` is synced, but they are not unreleased work.

### Changed

- Backfilled the `dev` changelog for the `main`-merged PR #910 knowledge/workspace beta readiness audit so the merged review-remediation scope stays visible before those code paths are forward-ported into `dev`.

### Added

- Documented the merged setup-audio rollout on `main`, including bundle-and-profile recommendations in `/setup`, offline audio-pack manifest export/import, persisted audio readiness state, and richer setup verification/remediation reporting.
- Documented merged Knowledge QA and Workspace Playground hardening on `main`, including note-id normalization, shared-link hydration fixes, stronger study/remediation and live-workspace coverage, and tighter workspace probe/runtime assertions.

### Fixed

- Documented merged reliability fixes on `main` across setup install-status typing and health collection, audio-pack path and compatibility handling, RAG sensitivity/vector-store metadata handling, quiz test-mode and provenance behavior, and assorted slides/workspace retry and Chroma state-tracking edge cases.


## [0.1.28] 2026-03-15

### Added

- Profile-aware curated audio bundles in `/setup`, with `light`, `balanced`, and `performance` resource tiers for the local hardware families and conservative recommendation scoring across bundle/profile pairs.
- A v1 setup audio pack service for manifest export/import, including selection identity capture, checksum validation, and compatibility checks for platform, architecture, and Python minor version.
- Setup readiness persistence for imported audio packs so pack metadata, compatibility status, and asset manifests are visible alongside the selected bundle/profile state.

### Changed

- The `/setup` audio UI now recommends both a hardware bundle and a resource profile, shows profile-specific disk/tier metadata, and sends `resource_profile` through provisioning and verification flows.
- Audio bundle documentation and speech onboarding guides now describe per-profile footprints and the distinction between online provisioning and v1 offline-pack import.

### Fixed

- Safe rerun and verification flows now stay aligned with the selected bundle/profile identity instead of treating every bundle as a single undifferentiated install target.
- Setup documentation no longer implies a fully offline dependency installer; the v1 offline-pack path is documented as manifest-and-model portability only.


## [0.1.27] 2026-03-15

### Added

- Bundle-first audio setup provisioning in `/setup` with a curated audio bundle catalog for `cpu_local`, `apple_local`, `nvidia_local`, and `hosted_plus_local_backup`, plus backend coverage for bundle selection and expansion.
- Hardware-aware audio bundle recommendations driven by detected setup machine profile data, with new setup APIs for recommendation retrieval and bundle provisioning.
- A persisted `audio_readiness` state model and setup endpoints for readiness inspection and reset so audio provisioning status no longer depends on the global setup completion flag.
- End-to-end audio verification and readiness classification for primary STT/TTS paths, including setup-facing health collection, remediation reporting, and integration coverage for recommendation, readiness, provisioning, and verification flows.
- A generator-backed audio bundle documentation path via `Helper_Scripts/generate_audio_bundle_docs.py`, along with design and implementation plan docs for the bundle rollout.

### Changed

- The `/setup` audio experience now defaults to curated bundle selection instead of exposing provider-level STT/TTS choices first, with detected hardware, prerequisite visibility, provisioning progress, safe rerun, verification, and readiness-report UX.
- Setup and speech onboarding guides were rewritten around the new bundle-first flow, including clearer separation between online provisioning, pre-seeded offline provisioning, and offline runtime after provisioning.

### Fixed

- Setup audio completion is now classified by real verification outcomes (`ready`, `ready_with_warnings`, `partial`, `failed`) instead of treating install completion as proof that the speech stack is usable.
- Final setup-scope verification and security checks were tightened for the touched installer paths, including Bandit-clean subprocess annotations and docs/test alignment for the new audio bundle workflow.


## [0.1.26] 2026-03-15

### Consolidated Release Summary (Merged PRs #790-#897)

- Added: Repo2Txt shipped across shared UI, web, and extension surfaces with GitHub and local sources, file-tree filtering, preview/copy/download flows, and better launcher discoverability. (PR #790)
- Added: Safety and admin surfaces expanded with the Family Guardrails Wizard, per-user moderation phrase lists, and router analytics usage tabs plus aggregate APIs for operators. (PRs #804, #810, #797)
- Added: Reading and research workflows grew with pinboard-style Collections enhancements, switchable unified RAG profiles, and multi-source quiz generation. (PRs #805, #796, #807)
- Added: MCP Hub management shipped across AuthNZ storage, API, WebUI, and extension settings for ACP profiles and external server lifecycle management. (PR #806)
- Added: Workflow capabilities expanded with kanban orchestration primitives, strict structured-output generation, structured QA chat workflows, unified queued-request handling, and connector-backed external file sync orchestration. (PRs #809, #818, #820, #823, #821)
- Changed: Audio and ingestion experiences were redesigned: the Speech Playground gained richer TTS and STT comparison workflows, while Quick Ingest became a 5-step wizard with live progress, retry/error classification, and minimize-to-background controls. (PRs #816, #827)
- Changed: Knowledge and watchlists moved to more progressive, task-oriented layouts with clearer defaults, navigation, empty states, and reliability feedback. (PRs #812, #813)
- Changed: Prompt and writing workflows were reorganized with a fuller prompt workspace, stronger filtering/discoverability, and a restructured Writing Playground inspector. (PRs #817, #815)
- Changed: Notes management was overhauled around decomposed editor/sidebar panes, progressive disclosure, and clearer save-status handling. (PR #826)
- Changed: Media compatibility cleanup reduced legacy shim behavior and made deprecation signaling more explicit across ingestion flows. (PR #794)
- Fixed: Platform reliability hardened across monitoring, benchmark recovery, shim cleanup, and core runtime paths, including sandbox admission/state handling, monitoring range interactions, and broader cleanup bundles that had previously been scattered across draft entries. (PRs #792, #793, #795, #798)
- Fixed: Chat reliability issues were addressed for tool routing parity, OpenRouter freeze cases, selected-chat failure states, and conflict/retry behavior. (PRs #811, #814)
- Fixed: ACP and admin surfaces received remediation for control auth, persistence, forks, login/auth proxy paths, privileged actions, and users views. (PRs #825, #829)
- Fixed: Repo2Txt was hardened for local source selection, GitHub provider permissions, worker recovery, and deterministic compile behavior. (PR #790)
- Added: Admin and operator surfaces became more authoritative across billing and feature gating, monitoring, DSR intake, backup scheduling, incident management, maintenance rotation, BYOK retention previews, and privileged-admin backend verification. (PRs #834, #862, #864, #868, #879, #880, #883, #877)
- Added: ACP and MCP Hub governance expanded with production-readiness hardening, persisted session and registry state, tool permissions and persona approvals, path-policy controls, OPA governance packs, capability adapter registries, runtime policy integration, and governance pack upgrade workflows. (PRs #838, #847, #848, #853, #875, #891, #893, #895, #897)
- Added: Persona, assistant, and flashcard workflows grew with Persona Garden chat integration, live exemplars, structured Q&A preview import, study assistant and scheduler follow-ups, per-deck FSRS, voice assistant building, and tighter persona setup targeting and handoff analytics. (PRs #833, #841, #845, #878, #889, #890, #892, #894, #896)
- Added: Workspace, ingestion, and companion capture capabilities expanded with ingestion source sync, explicit and bulk companion capture, source folders and collections, document workspace upgrades, MinerU PDF OCR, and git repository source sync for notes. (PRs #846, #860, #866, #873, #874, #882, #887)
- Added: Prompting, presentation, and workflow tooling expanded with structured prompts across Prompt Studio, llama.cpp grammar and thinking controls, Presentation Studio, and workflow diagnostics with investigation APIs and run inspection. (PRs #858, #850, #881, #888, #869)
- Added: Sandbox and model runtime capabilities expanded with macOS sandbox runtimes, admin diagnostics, real seatbelt execution, and runtime-aware Qwen3 TTS backend support. (PRs #852, #856, #859, #870)
- Changed: Major interface redesigns landed across the Writing Playground, Speech Playground Compose & Compare flow, Workspace Playground, Media Review, Moderation Playground, and the shared `/tts` speech route. (PRs #835, #836, #837, #840, #865, #871)
- Changed: Companion and chat coordination were tightened with quality controls, proactive follow-ups, workspace chat isolation and full sync, and reduced request bursts from lazy hydration. (PRs #867, #876, #872)
- Fixed: Reliability fixes addressed Quick Ingest session wiring, chat-workflows route exposure, sandbox workspace locking, media-review preview rendering, and admin UI prod-readiness fallbacks for local-only flows. (PRs #830, #832, #839, #855, #857)

### Added

- **Document Workspace UX/UI Audit** — Comprehensive improvements across accessibility, keyboard navigation, mobile responsiveness, and user control, based on Nielsen's 10 Usability Heuristics:
  - **Accessibility (WCAG)**: `aria-label` on all 5 TextSelectionPopover buttons (Copy, Highlight, Translate, Ask AI, Listen), `group-focus-within:opacity-100` on annotation edit/delete actions for keyboard discoverability, `aria-label` on chat textarea
  - **Keyboard shortcuts**: Cmd+G (go to page), Cmd+[/] (toggle panels), Cmd+/ (focus chat), Cmd+=/- /0 (zoom in/out/reset), F (fullscreen toggle), Escape to dismiss text selection popover
  - **Mobile bottom navigation bar**: Fixed 48px bottom nav with Sidebar/Document/Chat icons replacing Ant Design top tabs, proper `role="tablist"` and `aria-selected` semantics
  - **Mobile text selection bottom sheet**: Touch-friendly slide-up sheet with backdrop, safe area inset padding, drag handle, and text preview replacing floating popover on mobile
  - **Ask AI prompt templates**: Dropdown submenu with Explain, Summarize, Define terms, and Simplify options replacing single hardcoded prompt
  - **Drag-and-drop document upload**: `onDragOver`/`onDragLeave`/`onDrop` handlers with visual feedback and client-side file type validation (PDF/EPUB only)
  - **Recent documents in picker**: Last 5 opened documents shown above search results, persisted in localStorage
  - **Per-tab reading progress bar**: Thin progress indicator under each document tab driven by page/percentage
  - **Onboarding feature cards**: 4 dismissible cards (Highlight, Chat, Insights, Quiz) in empty viewer state, localStorage-gated
  - **Chat clear confirmation**: Popconfirm dialog before clearing chat history
  - **Sync recovery animation**: Pulse animation on sync indicator for 2 seconds after error-to-synced recovery
  - **Quiz preference persistence**: Question count, type, and difficulty saved to localStorage across sessions
  - **Expanded server-required guidance**: Setup instructions in server-offline state
  - **EPUB chapter title in toolbar**: Shows current chapter name on left side of viewer toolbar
  - **Tablet drawer decoupling**: Toggle buttons always visible on tablet; drawer state independent from desktop pane state
  - **Responsive drawer width**: `Math.min(360, window.innerWidth * 0.85)` instead of fixed pixel width
  - **Text2SQL security hardening**:
    - Added dedicated `sql.read` RBAC permission constant and seeded baseline grants for default `user`/`admin` roles
    - Added connector ACL enforcement for `POST /api/v1/text2sql/query` with explicit `403 unauthorized_target` response on denied targets
    - Added security regression tests for RBAC and ACL behavior (`test_text2sql_rbac_and_acl.py`)
    - Updated API docs for standalone Text2SQL and unified RAG SQL source usage (`sources=["sql"]`, `sql_target_id`)
- repo2txt V1 integration across shared UI, web, and extension options surfaces:
  - Added shared options route scaffold and route wiring for `/repo2txt`.
  - Added repo2txt page shell and interaction flow in shared UI.
  - Added GitHub provider support for repo2txt generation.
  - Added local file/folder provider support for repo2txt generation.
  - Added repo2txt file-tree state slice for selection/exclusion behavior.
  - Added repo2txt formatter and tokenizer worker pipeline.
  - Added locale keys and parity guard coverage for repo2txt copy.
  - Added Next.js wrapper route at `apps/tldw-frontend/pages/repo2txt.tsx`.
  - Added extension E2E coverage for options route loading and sidepanel link-out behavior:
    - `apps/extension/tests/e2e/repo2txt-options.spec.ts`
    - `apps/extension/tests/e2e/repo2txt-sidepanel-linkout.spec.ts`
- Added repo2txt discoverability in the launcher/shortcuts modal.
- Added docs coverage for repo2txt route behavior in:
  - `apps/DEVELOPMENT.md`
  - `apps/tldw-frontend/README.md`
  - `apps/extension/README.md`
- Added third-party notice attribution for upstream `repo2txt` (project + MIT license) in:
  - `THIRD_PARTY_NOTICES.txt`
- Added extension compile tsconfig and entrypoint module declarations:
  - `apps/extension/tsconfig.compile.json`
  - `apps/extension/types/tldw-ui-entries.d.ts`
- Pinboard-style Collections enhancements for Reading:
  - Added saved-search CRUD API surfaces:
    - `POST /api/v1/reading/saved-searches`
    - `GET /api/v1/reading/saved-searches`
    - `PATCH /api/v1/reading/saved-searches/{search_id}`
    - `DELETE /api/v1/reading/saved-searches/{search_id}`
  - Added Reading item-note link API surfaces:
    - `POST /api/v1/reading/items/{item_id}/links/note`
    - `GET /api/v1/reading/items/{item_id}/links`
    - `DELETE /api/v1/reading/items/{item_id}/links/note/{note_id}`
  - Added strict same-user note existence enforcement for link creation while keeping note-content lifecycle under `/api/v1/notes`.
  - Added archive-mode controls (`use_default|always|never`) and persisted archive metadata fields (`archive_requested`, `has_archive_copy`, `last_fetch_error`) in Reading responses.
  - Added backend and frontend coverage for saved searches, note links, archive controls, and feature-flag gating.
- Added changelog coverage for this session’s Collections strict-boundary delivery and review remediation pass.
- Family Guardrails Wizard rollout across WebUI + extension settings surfaces:
  - Added dedicated settings route `/settings/family-guardrails` with capability-aware gating and navigation metadata.
  - Added WebUI page wrapper at `apps/tldw-frontend/pages/settings/family-guardrails.tsx`.
  - Added extension route module and registry wiring parity:
    - `apps/tldw-frontend/extension/routes/option-family-guardrails-wizard.tsx`
    - `apps/tldw-frontend/extension/routes/route-registry.tsx`
- Family wizard backend contract and persistence surface:
  - Added family wizard request/response schemas in `tldw_Server_API/app/api/v1/schemas/family_wizard_schemas.py`.
  - Added family wizard draft/snapshot endpoints in `tldw_Server_API/app/api/v1/endpoints/family_wizard.py`.
  - Added guardian DB draft/member/relationship/plan persistence support in `tldw_Server_API/app/core/DB_Management/Guardian_DB.py`.
- Guardian moderation orchestration improvements:
  - Added queued family plan materialization on guardian acceptance.
  - Added strictest-wins shared-dependent policy conflict resolution path.
- Coverage and docs for the new workflow:
  - Added comprehensive Family Guardrails wizard unit/integration coverage across UI services, route parity, DB, schema, endpoint, and materialization flows.
  - Added Playwright workflow coverage for family setup, guardian mapping, templates, tracker blockers, and draft resume.
  - Added user guides:
    - `Docs/User_Guides/WebUI_Extension/Family_Guardian_Setup.md`
    - `Docs/User_Guides/WebUI_Extension/Family_Guardrails_Wizard_Guide.md`
- Quiz critical-path E2E coverage is now split into focused specs with shared strict helpers:
  - `apps/extension/tests/e2e/quiz-critical-edit.spec.ts`
  - `apps/extension/tests/e2e/quiz-critical-create.spec.ts`
  - `apps/extension/tests/e2e/quiz-critical-take-results.spec.ts`
  - `apps/extension/tests/e2e/utils/quiz-critical-helpers.ts`
- Added backend regression coverage to ensure the attempts listing route is not shadowed by dynamic quiz routes:
  - `tldw_Server_API/tests/Quizzes/test_quizzes_endpoint_integration.py`
- Moderation per-user phrase rule support across schema, runtime, and UX:
  - Added typed per-user override `rules` model (`id`, `pattern`, `is_regex`, `action`, `phase`) to moderation schemas.
  - Added runtime compilation of per-user rules with literal/regex handling and safety checks, then merged compiled rules into effective moderation policy resolution.
  - Added non-advanced Moderation Playground User-scope quick composer for phrase-list management:
    - `Banlist` entries map to `block`
    - `Notify list` entries map to `warn`
    - Optional regex toggle, per-item removal, and list views for `Banned phrases` and `Notify phrases`.
- Added moderation API and service test coverage for per-user rules:
  - Added contract coverage for `GET/PUT /api/v1/moderation/users/{user_id}` with `rules` payloads.
  - Added unit coverage for per-user rule compilation, dangerous-regex rejection, effective-policy merge behavior, and phase-aware action behavior.
- Added frontend service contract and component coverage for phrase-list workflows:
  - Added moderation service contract tests to verify rules roundtrip in user override requests/responses.
  - Added Moderation Playground quick-list tests for rendering, add/remove flows, duplicate and invalid-regex validation, and save-payload assertions.
- Watchlists UX redesign — progressive disclosure layout (PR #813):
  - Restructured watchlists from 8 horizontal tabs to 3 primary tabs (Feeds, Articles, Reports) with inline expandable secondary views (Monitors, Activity, Templates).
  - Added persistent collapsible health bar replacing the Overview tab, with 30s auto-refresh, health cards, and attention badges.
  - Added settings drawer (gear icon) replacing the Settings tab.
  - Added Cmd/Ctrl+K command palette with categorized commands (navigate, create, action) and fuzzy search.
  - Added keyboard shortcuts: 1/2/3 (tab switch), N (new entity), R (refresh), / (focus search), ? (help panel).
  - Added rich per-entity empty states with contextual descriptions and CTAs for feeds, monitors, activity, articles, reports, and templates.
  - Added "Show all views" toggle to restore original 8-tab layout for power users (persisted to localStorage).
  - Added mobile responsive layout: Select dropdown for tabs at <768px, full-width settings drawer on mobile.
  - Added run failure "common causes" section in RunDetailDrawer, pattern-matched by failure kind (auth, rate limit, timeout, network, TLS).
  - Added retry button to failed run notification toasts.
  - Added deep-link backward compatibility: old URL params (`?tab=sources`, `?tab=items`) map to new equivalents (`?tab=feeds`, `?tab=articles`).
  - Added 89 new i18n locale keys for all new UI elements.
- **Quick Ingest Wizard Redesign** — Replace 3-tab modal with 5-step progressive wizard:
  - **Step 1 — Add Content**: Combined file drop zone + multi-line URL paste, auto-detect content type with icons, inline validation (malformed URLs, duplicates, size limits), per-item remove, "Use defaults & process" quick mode for single items
  - **Step 2 — Configure**: Preset card selector (Quick/Standard/Deep) with per-queue time estimates, content-type-filtered options (audio language/diarization, document OCR, video captions shown only when relevant), storage mode (Server/Local), collapsible advanced options
  - **Step 3 — Review**: Confirmation checkpoint with per-item operation summary, contextual warnings (large files >50 MB, long estimated time >15 min, large batches >5 items), total time estimate
  - **Step 4 — Processing**: Per-item live progress dashboard with multi-stage indicators, current stage label + percentage, per-item cancel, overall summary bar (completed/processing/queued + elapsed/remaining), Cancel All and Minimize to Background buttons
  - **Step 5 — Results**: Grouped results (successes collapsed, errors expanded), error classification badges (Network/Format/Server + Retryable/Permanent), plain-language error descriptions, per-error Retry button, per-success Open/Chat/View actions, Retry All Errors batch button, Ingest More to restart
  - **Minimize-to-background floating widget**: Portal-rendered fixed-position widget (bottom-right) showing progress percentage, item count, estimated time, expand/restore button; auto-dismisses 10s after completion
  - **SSE real-time updates** via `useIngestSSE` hook: Connects to `GET /api/v1/media/ingest/jobs/events/stream`, handles `snapshot` and `job` events, maps backend statuses to wizard progress, exponential backoff reconnection (1s→10s)
  - **`IngestWizardContext`**: React context + `useReducer` managing wizard state (current step, queue items, preset config, processing state, minimized flag) with navigation guards
  - **`IngestWizardStepper`**: Horizontal breadcrumb stepper with accumulated context labels, click-to-revisit completed steps
  - **`timeEstimation.ts`**: Client-side heuristic time estimates by media type and preset (audio 10s+2s/MB, video 15s+3s/MB, document 3s+0.5s/MB, web ~8s) with preset multipliers
  - **`ErrorClassification.ts`**: Pattern-based error categorization with priority ordering and retryable/permanent flags
  - **`PresetSelector.tsx`**: Rewritten from dropdown to card layout with plain-language descriptions and dynamic time estimates
  - **Direct modal swap**: `QuickIngestButton.tsx` and `Sidepanel/Chat/form.tsx` now import `QuickIngestWizardModal` (no feature flag)
  - **`autoProcessQueued` backward compat**: New modal supports auto-skip to processing step when items are pre-queued (used by sidepanel chat form)
  - 70 new tests: `ErrorClassification.test.ts` (22), `timeEstimation.test.ts` (21), `IngestWizardContext.test.tsx` (13), `IngestWizardStepper.test.tsx` (7), `QuickIngestWizardModal.integration.test.tsx` (7 — full Steps 1→5 flow)
- Docker runner integration test (`test_docker_runner_integration.py`) for full container lifecycle validation (session → upload → run → artifacts → cleanup), skipped without Docker daemon.
- **TTS Listen Tab UX Redesign** — Two-zone layout (Workspace + Inspector Panel):
  - `CharacterProgressBar` component with color-coded thresholds and ARIA progressbar role
  - `VoicePreviewButton` component for inline voice previews via TTS API
  - `TtsStickyActionBar` with Play/Stop/Download controls, stream status indicator, and inspector toggle
  - `TtsProviderStrip` compact config summary strip with clickable tags and preset switcher
  - `TtsInspectorPanel` with Voice/Output/Advanced tabs, responsive drawer mode on mobile
  - `TtsVoiceTab`, `TtsOutputTab`, `TtsAdvancedTab` inspector tab components
  - Provider-conditional field visibility (browser shows voice only, openai shows model+voice, tldw shows full controls)
  - Multi-voice narration UI in Voice tab with role assignment cards (tldw provider only)
  - Inline `VoiceCloningManager` rendering in Advanced tab
  - Keyboard shortcuts: Ctrl/Cmd+Enter (play), Escape (stop), Ctrl/Cmd+. (toggle inspector)
  - `aria-live="polite"` on provider strip for screen reader announcements
  - 24 component tests across 6 test files
- **STT Playground Comparison-First Redesign** — Record once, compare across multiple models:
  - Rewrote `SttPlaygroundPage` from 736-line single-model tool into three-zone comparison architecture
  - **Zone 1 — RecordingStrip**: Record/stop with real-time duration timer, animated audio level meter (`role="meter"`), native audio playback, file upload (`accept="audio/*"`), collapsible settings gear toggle
  - **Zone 2 — ComparisonPanel**: Multi-select model picker, parallel transcription via `Promise.allSettled`, responsive card grid (1/2/3 cols), per-card skeleton loading, editable transcripts, latency + word count metrics, copy-to-clipboard, save to Notes, per-card retry on error
  - **Zone 3 — HistoryPanel**: Collapsible past recordings with re-compare (loads blob from IndexedDB), markdown export to clipboard, single-delete and confirmed clear-all via Modal
  - **Dexie/IndexedDB persistence** (`stt-recordings.ts`): Audio blobs stored with 20-recording cap and oldest-eviction, schema version bump in `schema.ts`
  - **`useAudioRecorder` hook**: MediaRecorder lifecycle, 200ms timer, blob retention, `loadBlob()` for re-compare, cleanup on unmount
  - **`useComparisonTranscribe` hook**: Parallel multi-model transcription, per-model status (pending/running/done/error), `performance.now()` latency, retry single model, multi-format response extraction
  - **`InlineSettingsPanel`**: Playground-local overrides for language, task, format, temperature, prompt, segmentation (progressive disclosure); "Reset to defaults" restores global settings
  - **Keyboard shortcuts**: Space to toggle record (when no text input focused), Cmd/Ctrl+Enter for Transcribe All, shortcut hints on buttons
  - **Accessibility**: Dynamic `aria-label` on record button with shortcut hint, `aria-live="polite"` on duration timer and transcript textareas, `role="region"` with model-specific labels on result cards, multi-state visual feedback (icon + color + text, not color alone)
  - 51 tests across 9 test files (Dexie store, both hooks, all 4 components, keyboard shortcuts, page integration)
- Text2SQL security hardening:
  - Added `sql.read` RBAC permission constant and seeded baseline grants for default `user` and `admin` roles.
  - Added SQL target ACL claims (`sql.target:*`, `sql.target:media_db`) and removed implicit default target allow.
  - Enforced connector ACL checks in `POST /api/v1/text2sql/query` with explicit `403 unauthorized_target` on denied targets.
  - Added RBAC/ACL regression tests in `tldw_Server_API/tests/Security/test_text2sql_rbac_and_acl.py`.
  - Added baseline seed consistency for `sql.read` in `rbac_seed` paths.
- API documentation updates for SQL retrieval:
  - Documented standalone Text2SQL endpoint in `Docs/API-related/API_README.md`.
  - Documented unified RAG SQL source usage (`sources=["sql"]`, `sql_target_id`) and required SQL ACL claims in `Docs/API-related/RAG_API_Documentation.md`.
- Chat Workflows web-shell regression coverage:
  - Added `apps/tldw-frontend/__tests__/pages/chat-workflows-route.test.tsx` to verify the Next.js page shim exists and still lazy-loads `@/routes/option-chat-workflows`.
  - Tightened `apps/packages/ui/src/routes/__tests__/chat-workflows-route.test.tsx` to keep the `/chat-workflows` workspace navigation metadata aligned with the shared route registry.
- **TTS "Compose & Compare" Redesign** — New A/B comparison workflow for the Speech Playground TTS tab:
  - **`UnifiedAudioPlayer`** (`components/Common/UnifiedAudioPlayer.tsx`): Single audio player component for all providers — play/pause/seek slider, time display, waveform visualization (via `WaveformCanvas`), download button; accepts `audioUrl`, `audioBlob`, or streaming mode; replaces per-provider player inconsistency
  - **`RenderStrip`** (`components/Option/Speech/RenderStrip.tsx`): Self-contained generation card with five states (`idle`, `generating`, `ready`, `playing`, `error`); config tags (provider, voice, format, speed) as clickable chips; embeds `UnifiedAudioPlayer` for playback and `TtsJobProgress` for long-running generations; undo notification on remove with 4-second restore window
  - **`useMultiRenderState`** hook (`hooks/useMultiRenderState.ts`): Manages array of render strips with independent generation lifecycle; actions: `addRender`, `removeRender`, `generateRender`, `generateAll`, `clearAll`, `playAllSequentially`; play-one-at-a-time enforcement (starting one pauses others); object URL lifecycle management (create on generate, revoke on remove/unmount)
  - **`VoicePickerModal`** (`components/Option/Speech/VoicePickerModal.tsx`): Unified voice selection across all 19 backend TTS providers; search input, recent voices row (last 5 from localStorage), provider-grouped catalog (Local Engines / Cloud Providers) with collapsible sections; inline `[Play]` preview per voice; capability badges (Stream, Clone); selecting a voice returns `{ provider, voice, model }` and auto-selects provider
  - **Render strips zone** in `SpeechPlaygroundPage.tsx`: Between text editor and action bar — maps `useMultiRenderState` to `RenderStrip` components; "Add Render", "Pick Voice", "Generate All", "Play All", "Clear" controls; per-strip generate, edit (opens voice picker), retry, remove actions
  - **Action bar extensions** in `TtsStickyActionBar.tsx`: "Add Render" button with separator, "Play All" button (shown when multiple ready strips exist)
  - **Smart defaults**: Last-used voice config persisted to `localStorage` for render strip defaults; recent voices tracked in voice picker
  - **Accessibility**: `role="region"` + `aria-label` on all strips and players; `role="option"` + keyboard Enter on voice picker items; `aria-label` on all interactive buttons
  - 36 new tests: `UnifiedAudioPlayer.test.tsx` (8), `RenderStrip.test.tsx` (11), `useMultiRenderState.test.ts` (10), `VoicePickerModal.test.tsx` (7)
- **Writing Playground UX overhaul** — Editor-dominant layout with collapsible drawers, based on Nielsen heuristic audit:
  - **Editor-dominant layout (H8 fix):** Removed `PageShell` max-width constraint; editor now fills all available viewport space instead of competing with permanently-visible sidebars
  - **Drawer-based panels:** Library and Inspector panels converted to collapsible sidebars (pinned on desktop ≥1100px, overlay Drawers on mobile <1100px) via `WritingPlaygroundShell`; toggle buttons in new compact top bar
  - **Prominent Generate button (H1/H6 fix):** Generate button moved from buried inspector sidebar to always-visible top bar; disabled state shows tooltip explaining why (no session, no model, offline, no chat provider)
  - **Generation visual feedback (H1 fix):** Pulsing ring animation on editor during generation; live elapsed-time counter in status bar; tok/s display
  - **Compact top bar:** Session name, model input, Generate button, diagnostics tag, and panel toggles in a single row; replaces removed page title/subtitle
  - **Status bar:** Token count, generation speed, elapsed time, save status, and Ctrl+Enter shortcut hint
  - **Decluttered toolbar (H8 fix):** Toolbar reduced from 12+ always-visible buttons to icon-only Undo/Redo + view mode toggle + overflow dropdown (Read Aloud, Pause/Resume, View Chunks, Insert, Search)
  - **Flexible editor:** Replaced fixed `rows={18}` textarea with `autoSize={{ minRows: 12 }}` and resizable styling; fixed double-scroll caused by nested overflow containers
  - **Terminology cleanup (H2 fix):** "Basic stopping mode" → "Stop condition"; "Inspect" tab → "Analysis" (both default label and override)
  - Updated 4 test files (32 assertions) to match new layout structure

### Changed

- Extension compile script now targets explicit config:
  - `apps/extension/package.json` `compile` now uses `tsc --noEmit -p tsconfig.compile.json`.
- Frontend compile script now uses webpack build path for deterministic completion in this environment:
  - `apps/tldw-frontend/package.json` `compile` now uses `next build --webpack` before token-sync verification.
- Updated Product PRD acceptance and test criteria for Reading saved-search and item-note link surfaces, including strict notes-boundary expectations.
- Improved the Collections implementation plan’s final commit-step readability by consolidating long `git add` instructions into grouped multiline commands.
- Character import preview UX now shows a dedicated `OK` button after successful upload completion so users can dismiss with explicit confirmation instead of relying on the modal close icon.
- GitHub Advanced Security triage for PR #753 was completed end-to-end:
  - Investigated each remaining CodeQL finding by rule/path and separated true issues from false positives.
  - Closed residual `py/path-injection` findings as false positives only after validating trusted-root containment in MLX tokenizer artifact resolution.
  - Stepped through failing checks until the PR returned to all-green status.
- Family Guardrails wizard UX simplification and resilience:
  - Household setup now uses preset-driven onboarding (family/caregiver/institutional templates) as the primary mode selector path.
  - Wizard copy and validation feedback are mode-aware (`guardian` vs `caregiver`) across setup, mapping, review, and tracker steps.
  - Single-guardian flows skip relationship mapping and preserve back-navigation symmetry from templates/review.
  - Large-family workflows now support bulk entry/table interactions with keyboard-assisted selection/removal and status-aware tracker guidance.
  - Wizard continues now enforce stronger inline step validation, duplicate/collision messaging, and deterministic resume-to-latest-draft behavior.
- Route capability and parity guardrails now enforce consistent Family Guardrails visibility/registration across shared UI, web, and extension route registries.
- Refined MCP Hub external server update flow to use a dedicated repository-level `update_external_server` path (direct `UPDATE` pattern) for consistency with ACP profile updates and clearer audit semantics.
- Extended settings/navigation indexing so MCP Hub management is discoverable in both settings and workspace-oriented routes.
- Hardened quiz endpoint routing by typing dynamic route segments (`{...:int}`) for quiz/question/attempt IDs in:
  - `tldw_Server_API/app/api/v1/endpoints/quizzes.py`
- Upgraded strict quiz E2E critical flows to hard assertions for:
  - edit metadata save + persisted verification (UI + API),
  - manual create flow persistence verification,
  - take/submit/results flow with explicit attempts API assertion.
- MCP Hub management end-to-end surfaces across AuthNZ storage, API, and WebUI/extension:
  - Added AuthNZ migrations for MCP Hub ACP profile and external server tables in SQLite and PostgreSQL bootstrap paths.
  - Added `McpHubRepo` and `McpHubService` for ACP profile CRUD and external server lifecycle handling, including encrypted secret storage and masked secret status responses.
  - Added MCP Hub management API contracts and routes under `/api/v1/mcp/hub` for ACP profiles, external servers, and secret set operations.
  - Added WebUI + extension MCP Hub page wiring and tabs (`AcpProfilesTab`, `ExternalServersTab`, `ToolCatalogsTab`) with shared route-registry coverage (`/mcp-hub`, `/settings/mcp-hub`).
  - Added frontend MCP Hub API client module/tests and route parity tests for web/extension settings exposure.
  - Added docs for architecture and usage:
    - `Docs/MCP/mcp_hub_management.md`
    - `Docs/MCP/README.md`
- Added backend and frontend regression coverage for MCP Hub migrations, repo/service behavior, API authorization boundaries, and tab interactions/error states.
- Enhanced moderation policy snapshots to include per-rule `phase` metadata alongside existing pattern/action/replacement/category fields.
- Updated Moderation Playground override payload normalization/comparison so `rules` participate in dirty-state detection and save/reset lifecycle.
- `/api/v1/audio/chat/stream` now supports overlapped LLM->TTS streaming by incrementally chunking LLM deltas into phrase commits against realtime TTS sessions.
- `/api/v1/audio/chat/stream` turn finalization now runs as cancellable per-turn tasks, enabling barge-in interruption and stale-output guards.
- `/api/v1/audio/stream/tts/realtime` now supports in-session `interrupt` by finishing/cancelling the active synthesis window, reopening a session with the same config, and continuing on the same WebSocket.
- `apps/packages/ui/src/hooks/useVoiceChatStream.tsx` now sends `interrupt` on barge-in while speaking and transitions back to `listening` on server `interrupted` frames.
- Updated audio protocol/docs to document new frames and overlap behavior:
  - `Docs/API/Audio_Chat.md`
  - `Docs/Audio_Streaming_Protocol.md`
- Renamed "Knowledge QA" heading to "Ask Your Library" with updated subtitle across empty state and tests.
- Redesigned web search toggle from ambiguous text to visually distinct pill with globe icon, filled/outline states, and proper `aria-label`/`aria-pressed` attributes.
- `KnowledgeQALayout` now conditionally renders based on layout mode:
  - Simple mode: single centered column, `CompactToolbar`, no history sidebar.
  - Research mode: three-column layout with `HistoryPane`, full `KnowledgeContextBar`, `EvidenceRail`.
  - Mobile always forces Simple mode layout; promotion toast hidden on mobile.
- `KnowledgeReadyState` guide section auto-collapses for returning users (via `useEffect` on async history load).
- Evidence rail auto-open now respects user intent via `useRef` tracking — won't reopen after manual close.
- Settings panel and evidence rail are now mutually exclusive (opening one closes the other).
- Refactored `Knowledge/index.tsx` settings page status display from nested ternaries to a `STATUS_COPY` map.
- Updated golden layout tests for new conditional rendering paths and component structure.
- Renamed watchlist tabs in UI to user-task language: Sources→Feeds, Jobs→Monitors, Runs→Activity, Items→Articles, Outputs→Reports.
- Updated first-run copy contract test to match "monitor health" terminology (was "run health").
- Default sidebar tab changed from "toc" to "insights" for better first-impression content
- Tab label font size increased from 10px to 11px for readability
- "Fit width" button renamed to "Reset zoom" with `RotateCcw` icon for accuracy
- Keyboard shortcuts modal updated to list only implemented shortcuts
- Updated misleading docstrings in `DockerRunner`, `SandboxService`, `LinuxLimaEnforcer`, and `MacOSLimaEnforcer` to accurately reflect implemented functionality.

### Removed

- No removals in this session.

### Fixed

- Fixed stale/cancelled turn output leakage by dropping outdated audio/LLM emissions after interruption.
- Fixed realtime TTS interruption flow to allow continued text commits without requiring WebSocket reconnect.
- Fixed voice websocket test stability in local environments by stubbing heavyweight STT dependency imports in targeted WS test modules.
- Fixed user override loading/reset normalization so persisted `rules` are preserved in draft state and correctly re-applied.
- Fixed Moderation Playground User ID input suffix rendering to remain structurally stable, preventing focus-loss behavior from dynamic suffix mount/unmount.
- Fixed route matching ambiguity where `/api/v1/quizzes/attempts` could be interpreted as `/{quiz_id}`, causing attempts list failures.
- Fixed strict take/results E2E behavior to fail fast with diagnostic screenshot when the started-quiz question list does not render.
- Fixed unsaved-create tab navigation handling to accept only the expected unsaved-changes prompt copy.
- Fixed MCP Hub list endpoint access-control gaps by constraining ACP profile and external server visibility to principal-allowed scopes (`global`, own `user`, member `org/team`) and returning `403` for forbidden explicit filters.
- Fixed PostgreSQL timestamp persistence in MCP Hub repo by preserving timezone-aware UTC datetimes for `TIMESTAMPTZ` writes.
- Fixed silent UI failures in MCP Hub tabs by surfacing user-visible Ant Design error alerts for load/create/save-secret failures.
- Fixed MCP Hub security hardening follow-ups flagged during review and revalidated with targeted tests and Bandit checks for touched backend paths.
- Fixed web/extension family wizard route wiring parity regressions and added explicit route-parity tests to prevent drift.
- Fixed family wizard tracker/review action targeting so blocked dependents route guardians back to the correct mapping context.
- Fixed targeted route-parity test path resolution to be cwd/worktree agnostic during Vitest runs.
- Fixed extension compile command failure caused by missing local `tsconfig.json` in `apps/extension`.
- Fixed frontend compile gate stalling under Turbopack in this environment by switching compile verification to webpack build mode.
- Fixed archive artifact creation in async paths by offloading blocking filesystem operations (`mkdir`, `write_text`) with `asyncio.to_thread`.
- Fixed archive metadata update reliability by removing silent suppression and logging/reporting metadata patch failures via `archive_error`.
- Fixed import-time crash risk from invalid archive env vars by introducing guarded integer parsing with safe defaults.
- Fixed saved-search input validation gaps:
  - Reject unsupported query keys and malformed query value types.
  - Reject whitespace-only search names (create and update).
  - Normalize and validate `sort`/filter payloads before persistence.
- Fixed endpoint typing clarity by adding explicit row-type annotations for saved-search and note-link response helpers.
- Fixed remaining security findings in PR #753:
  - Hardened MLX tokenizer artifact candidate path normalization and trusted-root enforcement in `tokenizer_resolver.py` to prevent traversal/out-of-root resolution.
  - Strengthened Notes attachment markdown escaping to include backslashes and newline normalization.
  - Strengthened Notes export YAML escaping for backslashes and control characters (`\r`, `\n`, `\t`) in frontmatter values.
  - Removed admin UI API key cleartext persistence in `sessionStorage`; API key auth now remains in-memory only for single-user mode.
  - Added/updated regression coverage for MLX path handling, notes frontmatter escaping, and admin auth API key storage behavior.
- Fixed blank `/settings/knowledge` page (Critical, H1 violation) — added connection-aware error states.
- Fixed `contextChangedSinceLastRun` always showing "Scope changed" badge due to broken `normalizeIdentifierSet` comparisons against empty string.
- Removed dead `normalizeIdentifierSet` function and stale `include_media_ids`/`include_note_ids` from `useMemo` dependency array.
- Fixed `InlineRecentSessions` crash on invalid timestamp strings (added `NaN` guard in `formatRelativeTime`).
- Fixed `CompactToolbar` source summary using magic number — extracted `ALL_SOURCES_THRESHOLD` constant.
- Fixed evidence rail auto-open loop where `useEffect` would immediately reopen rail after user closed it.
- Voice-streaming interruption + overlap protocol additions:
  - Added additive client `interrupt` and server `interrupted` frame handling for `/api/v1/audio/chat/stream`.
  - Added active turn identifiers (`turn_id`) for interruption acknowledgements.
  - Added `interrupt` recovery flow for `/api/v1/audio/stream/tts/realtime` that rotates to a fresh realtime session without closing the socket.
- Added streaming phrase chunker utility:
  - `tldw_Server_API/app/core/Streaming/phrase_chunker.py`
- Added backend regression coverage for voice overlap/cancellation:
  - `tldw_Server_API/tests/Audio/test_ws_audio_chat_stream.py` now covers idle interrupt safety, overlap ordering (`tts_start`/audio before final `llm_message`), inflight cancellation, and stale-audio suppression after interrupt.
  - `tldw_Server_API/tests/Audio/test_ws_tts_realtime_endpoint.py` now covers realtime TTS interrupt handling and post-interrupt continuation.
- Added frontend regression coverage for barge-in interruption behavior:
  - `apps/packages/ui/src/hooks/__tests__/useVoiceChatStream.interrupt.test.tsx`
- Extracted `InlineSecondarySection` component outside render function to prevent unnecessary React remounts.
- Stabilized `useWatchlistsCommands` actions object with `useMemo` to prevent command list recomputation on every render.
- Removed redundant `useEffect` for `writeSecondaryExpanded` (already persisted in toggle callback).
- Knowledge QA "Adaptive Progressive" UX redesign (Stages 1 & 2):
  - New `useLayoutMode` hook with Simple/Research mode toggle, localStorage persistence, and auto-promotion toast after 3+ Q&A turns.
  - New `CompactToolbar` component: condensed pill bar (Sources, Preset, Web toggle, Settings gear) for Simple mode.
  - New `InlineRecentSessions` component: horizontal scrollable row of recent search session cards for returning users in Simple mode.
  - New `KnowledgeReadyState` empty state with "Ask Your Library" heading, collapsible "How it works" guide, suggested prompts, and source/session action buttons.
  - Added "Open workspace" / "Simplify view" toggle button (bottom-right corner) for manual mode switching.
  - Added "Scope changed" badge in compact toolbar when search context diverges from last run.
- Added 50 new tests across 3 new test files:
  - `useLayoutMode.test.ts` (25 tests): mode defaults, persistence, auto-promotion, dismiss persistence.
  - `CompactToolbar.test.tsx` (12 tests): source summaries, preset labels, web toggle, callbacks, scope badge.
  - `InlineRecentSessions.test.tsx` (13 tests): rendering, max-5 limit, click-to-restore, relative time formatting.
- **Annotation undo ID preservation**: Undo now restores the original annotation object with its server-synced ID via direct `setState`, instead of calling `addAnnotation()` which generated a new ID causing server/client state divergence and duplicates
- **Removed Cmd+W shortcut**: Conflicted with browser tab close; removed from both handler and shortcuts modal
- **Stable DOM selectors**: Fullscreen toggle and go-to-page shortcuts now use `data-testid` attributes instead of fragile CSS class substring matching and Ant Design internal class selectors
- **Quiz preferences render performance**: Moved `localStorage` read + `JSON.parse` into `useState` initializer to avoid re-parsing on every render
- Fixed `PostgresStore._coerce_created_at()` `AttributeError`: moved method from `SQLiteStore` to `SandboxStore` base class so both SQLite and Postgres backends inherit it. Admin list/count endpoints with date filters on Postgres would crash without this fix.
- Fixed event loop closure causing cascading "Event loop is closed" test failures in `RunStreamHub._schedule_dispatch()`: now clears stale `self._loop` reference and falls through to the threading.Timer fallback. Added `reset_loop()` method for test fixture cleanup.
- Fixed config cache leaking between sandbox tests: added `_sandbox_clear_config_cache` and `_sandbox_reset_stream_hub` autouse fixtures to sandbox `conftest.py` so environment variable changes and stale event loop references don't bleed across tests.
- Added debug logging to 8 silent `except ... pass` handlers in `network_policy.py` (`expand_allowlist_to_targets`, `pin_dns_map`, `apply_egress_rules_atomic`, `delete_rules_by_label`) so iptables/DNS failures are observable instead of silently swallowed.
- Fixed `Manager.first-use.test.tsx` selectors to match updated button labels (`Filters` instead of `Advanced filters`, text queries instead of role queries for onboarding cards)
- Fixed temporal dead zone bug in `AddContentStep` where `newItems` array was spread inside its own initialization callback
- Fixed `ReviewStep` "Start Processing" button not initializing processing state (was only calling `goNext`, now calls `startProcessing()` first)
- Fixed `ReviewStep` passing `PresetConfig` object instead of preset name string to `estimateTotalSeconds()`
- Fixed Ant Design `Radio.Group` onChange type mismatch in `ConfigureStep`
- **Chat UI reliability bug squash**:
  - Preserved server chat sidebar data on recoverable refresh failures instead of collapsing to an empty state during transient auth/config/rate-limit issues
  - Added explicit selected server chat load states (`idle`, `loading`, `loaded`, `failed`) so chat switching no longer leaves the conversation pane blank on failed loads
  - Rendered a dedicated selected-chat failure state in the playground instead of the generic empty-chat shell
  - Stopped no-op server chat settings sync writes when only sync metadata changed, preventing version churn during chat load
  - Retried chat delete, restore, and update mutations once after optimistic-lock conflicts by fetching the latest chat version first
  - Clarified sidebar reliability states with stale-data warnings, unavailable refresh copy, and conflict-specific mutation error messaging for chat actions
- Restored Chat Workflows route exposure in the Next.js web app:
  - Added `apps/tldw-frontend/pages/chat-workflows.tsx` so `/chat-workflows` resolves instead of falling through to a missing-page state.
  - Preserved discoverability through existing launcher coverage targeting `/chat-workflows`.
- Chat UI regression coverage for server-chat reliability:
  - Added recoverable refresh regression coverage in `useServerChatHistory.test.ts`
  - Added selected-chat load state and stale-request guard coverage in `useServerChatLoader.test.ts`
  - Added selected-chat failure rendering coverage in `PlaygroundChat.server-load-state.test.tsx`
  - Added settings sync no-op coverage in `chat-settings.sync.test.ts`
  - Added stale-version mutation retry coverage in `tldw-api-client.chat-trash.test.ts` and `tldw-api-client.chat-mutations.test.ts`
  - Added sidebar reliability and conflict-feedback coverage in `ServerChatList.reliability.test.tsx`
- Sandbox runs no longer remain stuck in `starting` when Docker, Firecracker, or Lima runner startup fails; runner exceptions now persist a terminal `failed` state.
- `sandbox_runs_started_total` now increments only after a sandbox run scaffold is accepted, so rejected requests are no longer counted as started runs.
- Sandbox runtime admission now uses shared runtime preflight results across service and policy layers instead of diverging ad hoc availability booleans.
- Sandbox websocket log streams now stop emitting heartbeats after a run ends, preventing terminal `end` frames from being buried in multi-subscriber stress scenarios.
- Sandbox snapshot creation now tolerates transient files disappearing during concurrent atomic workspace writes, avoiding archive failures on temporary rename targets.
- `RunStreamHub` subscriber registration now works in synchronous Python 3.11 contexts where no default main-thread event loop exists.

## [0.1.25] 2026-02-01

### Added

- Repo2Txt V1 integration across shared UI, web app, and extension options (PR #790):
  - Added new shared options route `/repo2txt` with web page wrapper (`apps/tldw-frontend/pages/repo2txt.tsx`) and extension/options route registration.
  - Added Repo2Txt providers and contracts for GitHub + Local sources, including repository tree/file retrieval and local directory/zip ingestion.
  - Added Repo2Txt formatter pipeline with worker-backed token counting and structured output generation (directory tree + file contents).
  - Added Repo2Txt UI surfaces for provider selection, file filtering/selection, output preview, copy, and download flows.
  - Added Repo2Txt state management slice (Zustand) plus focused route/component/provider/store/formatter test coverage.
  - Added route/navigation integration in shared options registry and header shortcuts for Repo2Txt discoverability.
  - Added locale key coverage and synchronized locale mirrors for Repo2Txt copy across supported option locales.
  - Added extension E2E coverage for Repo2Txt options route rendering and sidepanel link-out behavior.
  - Added upstream repo2txt attribution updates in `THIRD_PARTY_NOTICES.txt`.
- Strict LimaVM sandbox provider parity across REST, MCP, and ACP:
  - Added Lima runtime capability/preflight contracts and host enforcement probing (`runtime_capabilities.py`, `runners/lima_enforcer.py`, `runners/lima_runner.py`).
  - Added strict fail-closed Lima admission and execution-time revalidation in sandbox service flows.
  - Added structured Lima error contracts for `runtime_unavailable` and `policy_unsupported` responses.
  - Added Lima runtime support in MCP `sandbox.run` tool contract and ACP sandbox runner validation.
  - Added Lima strict capability fields in runtime discovery schemas and API docs updates for strict mode semantics/platform constraints.
  - Added regression coverage for Lima strict admission/preflight/runtime discovery/no-fallback/error-contract behavior across Sandbox, MCP, and ACP test suites.
- PostgreSQL AuthNZ bootstrap schema file for CI/runtime startup safety:
  - Added `tldw_Server_API/Databases/Postgres/Schema/postgresql_users.sql` with core bootstrap tables (`users`, `organizations`, `teams`) and supporting indexes.
  - Added CI guard test `tldw_Server_API/tests/CI/test_postgres_schema_file_presence.py` to enforce bootstrap schema file presence/content.
- Strict token counting phase-1 foundation for writing and provider metadata:
  - Added shared tokenizer resolver service at `tldw_Server_API/app/core/LLM_Calls/tokenizer_resolver.py` to centralize provider/model tokenizer classification.
  - Added additive tokenizer metadata fields `count_accuracy` (`exact`/`unavailable`) and `strict_mode_effective` in writing tokenize/count/detokenize responses, writing capabilities payloads, and `/api/v1/llm/providers`.
  - Added exact tokenizer resolution paths for `ollama` (provider-native HTTP tokenize/detokenize probing) and `mlx` (active registry tokenizer with artifact fallback).
  - Added Bedrock `CountTokens` exact-count path (Anthropic-on-Bedrock model family) with model-level strict classification and mirrored metadata on `/api/v1/llm/providers`.
  - Added model-level exact classification for `groq` OpenAI-routed models (`openai/<model>`) via canonical `tiktoken` mapping.
  - Added explicit regression coverage that `deepseek` and `mistral` remain non-exact (`count_accuracy=unavailable`) until a verified provider-native exact tokenizer path is available.
  - Added strict writing token endpoint gate: when `STRICT_TOKEN_COUNTING=true`, non-exact tokenizer resolutions return HTTP `422`.
  - Added regression coverage for strict runtime propagation and tokenizer metadata mirroring across Writing and provider metadata tests.
- Alibaba Model Studio image backend support for `/api/v1/files/create` image generation via the new `modelstudio` backend.
- Model Studio adapter support for sync generation, async task submission/polling, and `auto` mode.
- Model Studio image configuration fields in `[Image-Generation]`:
  `modelstudio_image_base_url`, `modelstudio_image_api_key`, `modelstudio_image_default_model`, `modelstudio_image_region`, `modelstudio_image_mode`, `modelstudio_image_poll_interval_seconds`, `modelstudio_image_timeout_seconds`, `modelstudio_image_allowed_extra_params`.
- Qwen region-based endpoint presets for native HTTP chat routing (`sg`, `us`, `cn`) plus `qwen_api_region` config support.
- Curated Qwen model entries (`qwen-max`, `qwen-plus`, `qwen-turbo`) in model pricing/catalog metadata.
- Qwen provider mapping in LLM provider metadata endpoint wiring so Qwen models appear correctly.
- Regression coverage for Model Studio adapter behavior, config defaults, image allowlist behavior, image model listing, and Qwen base URL precedence/region routing.
- Workspace banners
  - Per-workspace custom header banner support in Research Workspace (`/workspace-playground`) with title, subtitle, and image.
  - New banner rendering surface in Workspace UI (`WorkspaceBanner`) with graceful no-image fallback styling.
  - “Customize banner” modal in Workspace header menu with upload, preview, save, remove-image, and reset flows.
  - Banner image normalization utility for local uploads (JPEG/PNG/WebP validation, resize, encoding, and byte-cap enforcement).
  - Extension parity route support for `/workspace-playground`.
  - Regression coverage for banner defaults, lifecycle persistence, bundle round-trip, header modal behavior, quota eviction, conflict labeling, and extension route parity.
- Skills authoring + seed UX
  - Added built-in `feynman-technique` skill under `tldw_Server_API/app/core/Skills/builtin/`.
  - Added importable `feynman-technique-template` skill under `Docs/Prompts/Skills/`.
  - Added Feynman prompt template at `Docs/Prompts/Academic-or-Studying/Feynman_Technique.md`.
  - Added Skills Manager built-ins seeding dropdown actions for both `Seed Missing Only` (`overwrite=false`) and `Seed and Overwrite Existing` (`overwrite=true`).
  - Added protocol-sync regression coverage for Feynman skill/prompt assets in `tldw_Server_API/tests/Skills/unit/test_feynman_assets_sync.py`.
- Chat slash Skills commands
  - Added backend `/skills` slash command to list available skills with optional filter support.
  - Added backend `/skill <name> [args]` slash command to execute a specific skill from chat.
  - Added privilege catalog scopes for `/skills` and `/skill` command execution.
  - Added command injection coverage for `/skill` and `/skills` system-mode behavior in `tldw_Server_API/tests/Chat_NEW/integration/test_chat_skill_commands_injection.py`.
- Added regression coverage ensuring Watchlists pipeline setup propagates HTML template format into generated job and output payloads.
- Watchlists guardrails and release-gate coverage:
  - Added static duplicate guard coverage for Watchlists source files (`useWatchlistsStore` selector reuse, duplicate top-level identifiers, duplicate interface keys).
  - Added `test:watchlists:typecheck` package script and wired it into the Watchlists scale gate workflow to prevent silent duplicate/type-regression drift.
  - Added/updated regression coverage for quick-setup candidate preview mocking, accessibility toggle labeling contracts, and run-notification polling harness consistency.
- RAG pipeline parity improvements:
  - Added pre-retrieval clarification gating (`clarification_gate.py`) with heuristic-first ambiguity detection and timeout-bounded fallback behavior.
  - Added unified request fields for clarification/dedup controls: `enable_pre_retrieval_clarification`, `clarification_timeout_sec`, and `enable_research_action_dedup`.
  - Added unified-pipeline clarification short-circuit for ambiguous generation requests (`200 OK` with clarifying prompt in `generated_answer` plus clarification metadata).
  - Added research-loop action-signature dedup (web/academic/discussion/local DB) with result reuse and `action_dedup` metadata reporting.
  - Added regression coverage for schema acceptance, clarification short-circuit behavior, clarification metric emission, action-signature dedup (unit + integration), and `/api/v1/rag/features` contract updates.
- Notes moodboard remediation coverage:
  - Added backend regression assertions for paged moodboard note listing and true `total` reporting in:
    - `tldw_Server_API/tests/Notes_NEW/unit/test_notes_moodboard_db.py`
    - `tldw_Server_API/tests/Notes_NEW/integration/test_moodboards_api.py`
  - Added/expanded frontend stage42 moodboard tests covering lazy moodboard fetch behavior and moodboard pagination controls/navigation.
- Slack/Discord endpoint modularization follow-up:
  - Added dedicated OAuth/admin handler modules:
    - `tldw_Server_API/app/api/v1/endpoints/slack_oauth_admin.py`
    - `tldw_Server_API/app/api/v1/endpoints/discord_oauth_admin.py`
  - Added delegated route wiring in primary endpoint modules while preserving existing API paths/function names and test monkeypatch compatibility.
- Jobs notifications abstraction hardening:
  - Added `JobManager.list_job_events_after(...)` to centralize event-stream retrieval behind Jobs core abstractions.
  - Added/updated bridge regression coverage to validate abstraction-backed notifications event processing behavior.
- Reminders/notifications review-remediation coverage:
  - Added API/DB regressions for scheduler-managed PATCH field rejection, dismissed-notification list filtering, reminders scheduler failure logging, and snooze reconciliation behavior.
- Writing Playground Phase-1 UI and diagnostics experience:
  - Added modular Writing Playground structure components (`WritingPlaygroundShell`, `WritingPlaygroundLibraryPanel`, `WritingPlaygroundEditorPanel`, `WritingPlaygroundInspectorPanel`) with tabbed inspector routing for Generation, Planning, and Diagnostics.
  - Added dedicated diagnostics UI components (`WritingPlaygroundDiagnosticsPanel`, `WritingPlaygroundResponseInspectorCard`, `WritingPlaygroundTokenInspectorCard`, `WritingPlaygroundWordcloudCard`) with shared diagnostics prop contracts.
  - Added utility helpers and coverage for diagnostics state summarization and responsive layout classification.
  - Added extension E2E coverage for inspector tab keyboard navigation and editor-content persistence across tab switches in `apps/extension/tests/e2e/writing-playground-themes-templates.spec.ts`.

### Changed
- Repo2Txt implementation hardening updates after review:
  - Repo2Txt page state now subscribes to the vanilla Zustand store via `useStore` instead of mirroring store state with local React state copies.
  - Token counting now uses `gpt-tokenizer` in Repo2Txt tokenizer worker paths (with guarded fallback behavior).
  - Repo2Txt user-facing strings now resolve through `useTranslation` + `option:repo2txt.*` keys instead of hardcoded English copy.
  - Repo2Txt output file fetching now uses bounded concurrency with progress status updates instead of unbounded `Promise.all` fanout.
- CI gate classification now computes `coverage_required` via dedicated coverage globs instead of mirroring `backend_changed`, preserving backend gate behavior while allowing workflow-only exclusions.
- Media ingestion compatibility reduction (phase 1):
  - Added shared endpoint helpers for compatibility patchpoints and input contracts (`compat_patchpoints.py`, `input_contracts.py`).
  - Added explicit media deprecation signaling helper (`deprecation_signals.py`) and wired additive deprecation headers for legacy `urls=[""]` sentinel compatibility flows on process endpoints.
  - Marked media legacy shim surface as adapter-only (`LEGACY_MEDIA_SHIM_MODE = "adapter_only"`).
  - Added regression tests for deprecation signals, compatibility patchpoints, input contract matrix, and shim adapter-only contract.
- Writing Playground settings parsing now validates `basic_stopping_mode_type` via a typed supported-mode allowlist in payload normalization.
- Workspace snapshot lifecycle now fully persists banner state across create/switch/duplicate/archive/restore/import/export pathways.
- Workspace bundle schema now includes `workspaceBanner` and preserves banner state on zip/json import/export.
- Cross-tab conflict detection now tracks `workspaceBanner` as an explicit conflict field.
- Storage recovery logic now evicts archived banner images before more destructive workspace eviction steps.
- Persistence diagnostics now surface a dedicated `workspaceBanner` byte section.
- ZIP import parsing now supports environments without `File.arrayBuffer()` via a safe fallback reader path.
- Qwen base URL resolution precedence is now explicitly ordered as:
  request `base_url` -> `QWEN_BASE_URL` -> config `qwen_api.api_base_url` -> region preset.
- Model Studio base URL resolution now uses region presets when explicit base URL overrides are unset.
- Model Studio payload construction was refactored to remove duplicate model/extra-parameter logic across sync and async builders.
- Env-var and image setup docs were updated for Model Studio and Qwen routing, including grouped readability improvements for `[Image-Generation]` key listings.
- Feynman skill/prompt assets now use a shared `protocol_version` marker key (replacing mixed legacy markers).
- Importable `feynman-technique-template` now defaults to `disable-model-invocation: true` to avoid duplicate auto-invocable behavior after import.
- Watchlists pipeline contract now carries selected template format (`md` or `html`) through job defaults and output-create payload construction instead of forcing Markdown.
- Watchlists source delete confirmation copy now reuses a single locale key across standard and in-use delete flows to reduce translation-key duplication.
- Watchlists guided quick setup now uses a single audio preference field (`includeAudioBriefing`) across telemetry, preview copy, and submission flow instead of dual field state.
- RAG features/capabilities surfaces now advertise pre-retrieval clarification and research action-dedup support (`/api/v1/rag/features`, `/api/v1/rag/capabilities`, API guide, and capabilities docs).
- Chat command routing now passes Skills command context from the chat endpoint into the command router so `/skill` execution can resolve and run skills consistently.
- Route-toggle policy now allows environment override application during test mode (`is_test_mode()`), preventing collection-order drift between explicit pytest runtime markers and test-mode configuration.
- Notes moodboard API/DB behavior:
  - Moodboard note listing now performs SQL-level union/collapse/pagination for manual + smart-rule membership instead of full in-memory merge/sort/slice.
  - Moodboard notes endpoint now reports a true `total` via `count_moodboard_notes(...)` while preserving `count` for the current page.
  - Moodboard endpoint signatures now include explicit return type hints, helper docstrings, and normalized function signature formatting.
  - Async moodboard endpoints now offload synchronous DB operations via `asyncio.to_thread` to avoid event-loop blocking.
- Notes moodboard WebUI behavior:
  - Moodboard query fetching is now gated to active moodboard view (`listMode=active` + `listViewMode=moodboard`) instead of eager active-mode fetches.
  - Moodboard list retrieval now iterates paged API requests and deduplicates IDs, removing the practical fixed-size fetch cap behavior.
  - Moodboard view now includes local pagination controls (page-size selector, prev/next, summary/index) backed by paged API requests.
  - Moodboard rename/delete expected-version handling now uses the simplified `selectedMoodboard.version ?? 1` path.
- Slack/Discord endpoint organization:
  - `slack.py` and `discord.py` now delegate OAuth/admin routes to focused modules, reducing endpoint-file size and separating routing from lifecycle/policy internals.
- Notifications/reminders endpoint behavior:
  - Notifications snooze now delegates task creation to `RemindersService` and performs immediate best-effort scheduler reconciliation.
  - Reminders create/update/delete endpoints now keep best-effort scheduling semantics but log reconciliation/unschedule failures instead of silently suppressing them.
  - Notifications SSE/list-window query helpers now align on active-inbox semantics by excluding dismissed rows from non-archived query paths.
  - Notifications endpoint handlers and reminders/notifications schemas now include expanded docstrings and explicit SSE generator return typing for stronger API-contract readability.
- Jobs notifications bridge:
  - `jobs_notifications_service` now consumes Jobs manager event-list APIs instead of in-service raw `job_events` SQL queries.
- Frontend/watchlists CI gate execution paths were re-baselined for deterministic branch runs:
  - Frontend UX gates now use a stable Bun-based dependency/install + Playwright invocation flow with a single all-pages smoke gate entrypoint.
  - Watchlists extension strict gate flow now preserves explicit launch/target wait timeout controls and aligns with the stable extension-launch helper contract.
  - All-pages smoke gate behavior now follows the stabilized route traversal baseline used by the current release-gate suite.
- Writing Playground UI interaction behavior:
  - Moved template/theme/chat-mode and context controls from the Generation inspector view into Planning for clearer IA separation.
  - Added compact-mode shell grid overrides plus `data-testid` layout markers to improve narrow-layout behavior and regression observability.
- Improved inspector keyboard interaction to support Arrow/Home/End traversal with active-tab focus movement.
- RAG streaming/profile parity hardening (PR #796 follow-up):
  - Streamed agentic retrieval now resolves strategy and retrieval/generation knobs from profile-aware `effective_payload` defaults instead of raw request-only fields.
  - Async generation paths now warm RAG prompt templates via event-loop-safe thread offload before generator instantiation.
  - Two-tier reranker runtime degradation now logs the underlying exception prior to profile degradation fallback (`two_tier` -> `hybrid`).
  - Added/updated regression coverage for stream parity and prompt-loader warmup behavior, including typed test signatures/docstrings in touched RAG test modules.

### Removed
- No removals in this session.

### Fixed

- Fixed Repo2Txt local source selection reliability:
  - Replaced ambiguous local multi-file picker with explicit directory (`webkitdirectory`) and zip pickers.
  - Added local duplicate-filename collision guard when directory context is unavailable.
  - Reset local file input value after selection to allow repeat-selection workflows.
- Fixed Repo2Txt extension reliability for GitHub provider by declaring `https://api.github.com/*` in extension `host_permissions`.
- Fixed Repo2Txt tokenizer worker hang risk by adding worker `onerror`/`onmessageerror` handling, per-request timeouts, pending-request cleanup, and worker recovery re-init.
- Fixed portability gaps in the Repo2Txt implementation plan by replacing machine-specific absolute paths with `<repo_root>` / `<repo_worktree>` placeholders.
- Fixed Lima strict-policy contract gaps:
  - Rejected unsupported `allowlist` strict mode until enforcement support exists, removing false-positive strict capability advertisement.
  - Added foreground execution-time preflight failure handling so Lima policy/preflight failures mark runs failed consistently (matching background behavior).
  - Removed unconditional Docker fallback suggestion behavior for Firecracker runtime-unavailable paths.
  - Prevented WSL/Windows readiness override bypass in Lima enforcer preflight checks.
- Fixed CI gate/classifier runtime issues by repairing `Helper_Scripts/ci/path_classifier.py` syntax and output wiring.
- Fixed frontend gate parsing failure in `apps/packages/ui/src/components/Option/WritingPlayground/index.tsx` caused by malformed basic stopping mode expression.
- Fixed Full Suite multi-user startup regressions (`relation "organizations" does not exist`) by extending PostgreSQL bootstrap schema coverage to include organization/team dependencies.
- Fixed tokenizer resolution error precedence so non-native providers no longer surface misleading provider-native configuration errors when tokenizer lookup is unavailable.
- Fixed `modelstudio_image_mode=auto` to actually do sync-first fallback to async.
- Fixed validation so `payload.extra_params.mode` is accepted for Model Studio control flow without requiring passthrough allowlisting.
- Fixed user-facing error hygiene by sanitizing Model Studio transport exception details while logging internals.
- Fixed potential SSRF path by validating response-provided remote image URLs against egress policy/allowlist before fetch.
- Fixed `modelstudio_image_region` no-op behavior by wiring it into endpoint selection.
- Fixed missing docstring on `_coerce_choice` in image generation config helpers.
- Fixed bundle import compatibility in environments lacking `File.arrayBuffer()`.
- Fixed invalid imported banner image payload handling to fail soft (drop bad image, preserve banner text fields).
- Fixed a Watchlists UC2 mismatch where selecting an HTML template could still generate Markdown outputs due to hardcoded `default_format`/`format`.
- Fixed duplicate English locale maintenance drift for source delete undo-window messaging by consolidating copy to `sources.deleteConfirmDescription`.
- Fixed newly added Watchlists API audio-briefing tests to comply with typing/docstring standards by adding explicit fixture type hints, return annotations, and test docstrings.
- Fixed Watchlists static-guard false positives by distinguishing type/value namespaces and limiting interface-property scans to top-level declarations.
- Fixed Watchlists quick-setup review/test-flow regressions caused by stale CTA label assumptions and missing source-preview service mocks in the Overview test suite.
- Fixed Watchlists a11y/load-retry test drift for Sources/Monitors toggles by aligning assertions with row-context ARIA labels and current table-render behavior.
- Fixed redundant iterative research-loop calls for equivalent action/query signatures by reusing previously successful action outputs.
- Fixed `/skill` command error handling to convert unexpected skill-resolution/runtime exceptions into a structured command error response instead of bubbling unhandled exceptions.
- Fixed `tldw_Server_API/tests/Skills/integration/test_skills_api.py` startup abort risk by setting minimal test-route env toggles early and lazily importing `app.main` within the fixture, avoiding heavy module side effects at collection time.
- Fixed moodboard create endpoint robustness by handling unexpected `None` ID returns before integer conversion.
- Fixed moodboard docs path placeholder inconsistency by using `{moodboard_id}` for `GET /moodboards/{moodboard_id}/notes`.
- Fixed reminder task PATCH safety by removing scheduler-owned fields (`last_status`, `next_run_at`, `last_run_at`) from public update schema to prevent user-driven scheduler state corruption.
- Fixed dismissed-notification inbox consistency by excluding dismissed rows from non-archived list/stream query paths, aligning unread-count semantics with visible inbox rows.
- Fixed hidden scheduler-sync failures in reminders task endpoints by surfacing non-critical reconcile/unschedule exceptions in warning logs.
- Fixed strict watchlists no-skip gate regressions caused by stale/undefined local assertions in E2E specs and aligned those checks to deterministic harness behavior.
- Fixed extension E2E launch instability in CI by removing unsupported forced Playwright channel behavior and retaining explicit timeout override controls in workflow env.
- Fixed UX smoke gate branch instability by restoring the stabilized all-pages gate command path and traversal behavior expected by current frontend release gates.
- Fixed Writing Playground diagnostics prop leakage by removing `enabled` from card-prop spreads before passing props into inspector card components.
- Fixed monitoring metrics-history range interactions to avoid redundant API loads on manual range selection/apply and to avoid interval resets/reloads while editing draft custom-range inputs.
- Fixed monitoring custom-range UX by clearing range validation errors when users edit custom range start/end values.


## [0.1.24] 2026-02-22

### Added

- Persona memory namespace resilience improvements:
  - Added deterministic persistent fallback namespace keying when `scope_snapshot_id` is missing:
    - `persistent_fallback_sid_<sha256(session_id)>` in persona memory integration.
  - Added deterministic legacy persistent namespace mapping for older null-scope entries:
    - `persistent_legacy_pid_<sha256(user_id:persona_id)>`.
  - Added DB-level namespace backfill helper:
    - `backfill_persona_memory_scope_namespace(...)` on `CharactersRAGDB`.
- Persona regression coverage additions:
  - Added persistent fallback namespace isolation test for missing-scope persistent sessions.
  - Added retrieval-triggered legacy null-scope backfill test for persistent persona memory entries.
  - Added DB unit test verifying selective backfill behavior (only missing-scope rows, optional missing-session gate).
- Locale rollout completion for persona unsaved-draft prompts:
  - Added localized `persona.unsavedState*` prompt copy for remaining non-English sidepanel locales:
    - `ar`, `da`, `fa`, `it`, `ko`, `ml`, `no`, `pt-BR`, `ru`, `sv`, `uk`, `zh-TW`.
- Added implementation-plan docs for this session’s persona slices (stage 23 locale rollout, stage 24 namespace fallback, and stage 25 legacy namespace backfill).
- Watchlists UX IA/onboarding improvements:
  - Aligned user-facing Watchlists terminology for Activity/Reports across tabs, overview cards, and help labels.
  - Added always-visible Watchlists task shortcuts (`Set up feeds`, `Configure monitors`, `Check activity`, `Review articles`, `View reports`) for direct navigation.
  - Expanded guided quick setup with goal selection (`Generate briefing reports` vs `Feed review only`) and destination routing to Reports when briefing setup completes without run-now.
  - Refreshed guided-tour copy to explicitly explain feed -> monitor -> activity -> articles -> reports pipeline relationships.
  - Added onboarding telemetry capture for quick setup and guided tour funnels to measure step completion and drop-off.
- Watchlists briefing/audio delivery UX improvements:
  - Added audio briefing controls in monitor configuration for voice, speed, and target duration with safe range normalization.
  - Added monitor authoring modes (`Basic` vs `Advanced`) to reduce first-run form complexity while preserving advanced state in payloads.
  - Added template editor authoring modes (`Basic` vs `Advanced`) to separate focused editing from expert tools (snippets/docs/version tools).
  - Added Basic-mode template recipe builder with structured presets (`briefing_md`, `newsletter_html`, `mece_md`) and one-click recipe application.
  - Added explicit warning when advanced monitor settings are hidden by switching back to Basic mode.
  - Added advanced filter scaffolding with per-rule plain-language summaries, regex examples/flags, and inline regex validation feedback.
  - Added early `Preview impact` action in filter authoring to expose sample ingestion outcomes sooner in the workflow.
  - Added advanced cron scaffolding with five-field guidance, invalid-format hints, and one-click schedule examples (`Daily 09:00`, `Weekdays 08:00`, `Every 6 hours`).
  - Added monitor/template authoring telemetry for start, mode-switch, save, Basic-step completion, and recipe-application adoption tracking.
  - Added a unified Watchlists overview health model with cross-tab attention badges (Feeds/Activity/Reports) and direct "attention needed" deep links from Overview.
  - Extended watchlists output prefs typing to include audio briefing fields used by backend workflow orchestration.
  - Improved Outputs artifact visibility with explicit Markdown/HTML/Audio badges in table rows.
  - Added binary-safe audio output download support to prevent corrupted MP3 delivery.
  - Added in-drawer audio playback for generated audio outputs alongside existing text/HTML preview flows.
  - Hardened live RSS E2E briefing tests to current Watchlists response contracts (`run.stats.*`, source-preview `total/items`) and validated UC2 real-feed flow end-to-end.
  - Added regression coverage for audio monitor payload behavior, output artifact metadata classification, and drawer audio preview rendering.
- Watchlists reliability/remediation UX improvements:
  - Standardized monitor/source/run error remediation copy via shared `mapWatchlistsError` usage in source test preflight, run detail load failures, and monitor save fallback handling.
  - Added DNS/TLS-specific remediation mapping and locale keys to reduce ambiguous failure handling.
  - Added direct retry affordances on source preflight and run-detail load failure surfaces with regression coverage.
  - Added grouped run notification fan-in with dedupe and deep-link payloads to prevent repeated toast spam during multi-run failure bursts.
  - Added stalled-run detection in notification polling and a persistent Runs-tab reliability attention banner with direct run/filter actions.
- Watchlists article workflow and scale guardrail improvements:
  - Added explicit route query handoff for Watchlists tab/filter deep links (`tab`, source/status/smart/search, job/run/output IDs) so cross-tab context is restorable and testable.
  - Added regression coverage for article-to-monitor/run/reports handoff and include-in-next-briefing action paths.
  - Added shared watchlists scale guardrail metadata (`WATCHLISTS_SCALE_GUARDRAILS`, `WATCHLISTS_SCALE_SCENARIOS`) and wired perf/load tests to those constants for repeatable threshold tracking.
- Watchlists accessibility and inclusivity hardening (Plan 06 closeout):
  - Completed staged accessibility delivery for keyboard focus restoration, screen-reader live announcements, non-color status encoding, and plain-language onboarding/scheduling/template guidance.
  - Added release-gate checklist pass-rate tracking for Watchlists accessibility categories and recorded residual non-critical/manual review items.
  - Confirmed accessibility regression matrix remains green in touched flows with no critical keyboard/SR defects.
- Watchlists coordinated UX program closeout:
  - Added a cross-stream closeout report with verification summary and owned deferred backlog.
- Chat rich-text regression coverage additions:
  - Added `st_compat` LaTeX rendering regression test for inline and block math in:
    - `apps/packages/ui/src/utils/__tests__/chat-rich-text.test.ts`

### Changed

- Persona locale parity test enforcement:
  - Updated sidepanel persona locale test to require non-English localized copy for all non-English locale bundles (not only priority locales).
- Persona WS auth test harness/runtime stability:
  - Updated Persona WS auth tests to mount a local `FastAPI` app with persona router instead of importing `app.main`.
  - Updated API key manager test doubles to align with current auth validation call signature (`required_scope` support).
- Persona persistent-memory retrieval behavior:
  - Retrieval path now performs legacy namespace reconciliation/backfill for persistent mode when runtime scope is missing, while preserving explicit scope/session namespace behavior.
- Chat rich-text rendering pipeline:
  - Updated `st_compat` rendering to use a dedicated `Marked` instance with KaTeX extension wiring (matching existing markdown math support expectations).

### Removed

- No removals in this session.

### Fixed

- Fixed persistent-scoped persona memory retrieval blackhole cases when `scope_snapshot_id` is absent by introducing deterministic fallback namespace keying.
- Fixed backward compatibility for older persistent persona memory rows with null `scope_snapshot_id` by adding deterministic legacy namespace mapping and scoped backfill.
- Fixed Persona full-suite runtime instability caused by heavy app import side effects in auth tests.
- Fixed Persona auth test contract drift with API key validation scope handling.
- Fixed Watchlists OPML bulk import preflight handling for wrapped upload objects (`originFileObj`), restoring `SourcesBulkImport.preflight-commit` test coverage.
- Fixed Watchlists admin runs wrapper route contract by restoring redirect behavior to `/admin/server`.
- Fixed Watchlists suite runtime abort path in constrained environments by stubbing heavy STT imports (`torch`/`faster_whisper`/`transformers`) in Watchlists test setup.
- Fixed missing LaTeX rendering in `st_compat` chat rich-text mode by enabling KaTeX processing for the `marked`-based render path.

## [0.1.23] 2026-02-22

### Added

- OpenAI OAuth BYOK account-linking support (opencode-style) under existing user key routes:
  - Added `POST /api/v1/users/keys/openai/oauth/authorize`.
  - Added `GET /api/v1/users/keys/openai/oauth/callback`.
  - Added `GET /api/v1/users/keys/openai/oauth/status`.
  - Added `POST /api/v1/users/keys/openai/oauth/refresh`.
  - Added `DELETE /api/v1/users/keys/openai/oauth`.
  - Added `POST /api/v1/users/keys/openai/source` for active credential source switching.
- OpenAI OAuth UI linkage in settings:
  - Added OpenAI account-linking card actions for `Connect OpenAI`, `Check status`, `Refresh`, `Disconnect`, and `Use API Key Instead`.
  - Added frontend API client methods/types and OpenAPI guard entries for the new OpenAI OAuth routes.
- OAuth/credential lifecycle coverage additions:
  - Added SQLite state-repository cap enforcement coverage for outstanding OAuth state rows.
  - Added frontend service-level regression coverage for OpenAI OAuth endpoint contracts.
- Workspace account storage wiring in `/workspace-playground`:
  - Added authenticated client support for `GET /api/v1/users/storage`.
  - Added account quota fallback via `GET /api/v1/users/me/profile?sections=quotas`.
  - Added workspace header support for account usage/quota alongside local payload usage.
- Quick Chat pop-out context state support:
  - Added source-route serialization/restore for pop-out sessions so docs-mode retrieval and guide routing remain page-aware.
  - Added dedicated pop-out state normalization/validation helper for safer session payload parsing.
- Workspace persistence architecture upgrades:
  - Added split-key persistence (`index` + per-workspace `snapshot`/`chat`) with legacy monolith migration.
  - Added IndexedDB offload path for heavy chat/artifact payloads with localStorage pointer metadata.
  - Added rollout controls for split-key and IndexedDB offload (env + localStorage feature flags).
  - Added development diagnostics for workspace persistence payload size/write-count tracking.
  - Added design documentation: `Docs/Design/Workspace_Persistence_Architecture.md`.
- Expanded regression coverage:
  - Added API client tests for `/api/v1/users/storage`.
  - Added workspace persistence tests for split-key migration/fallback, IndexedDB flag-off behavior, chat-retention bounds, and server-backed artifact truncation.
  - Added backend user-profile quota tests for live storage override and fallback behavior.
  - Added Quick Chat regression tests for pop-out state parsing, sidepanel tutorial resolution behavior, and workflow-card parsing without explicit `routeLabel`.
- Added and completed implementation plans for workspace UI refresh and workspace storage efficiency rollout.
- Request-core security regression coverage:
  - Added tests for default-deny absolute URL behavior, explicit absolute-origin allowlist behavior, and no-auth-header behavior for allowlisted absolute requests.
- HTTP egress DNS pinning regression coverage:
  - Added tests for egress resolved-IP override behavior and resolved-IP propagation in policy evaluation.
  - Added HTTP client tests ensuring per-request host resolution is pinned across repeated egress checks and redirect hops.
- Watchlists selector safety hardening:
  - Added guardrails for user-controlled selector expressions so overly complex XPath/CSS rules are rejected during both selector validation and runtime selection.
  - Added environment-configurable selector limits:
    - `WATCHLIST_SELECTOR_MAX_EXPR_LEN`
    - `WATCHLIST_SELECTOR_MAX_XPATH_DESCENDANT_STEPS`
    - `WATCHLIST_SELECTOR_MAX_XPATH_PREDICATES`
    - `WATCHLIST_SELECTOR_MAX_XPATH_FUNCTION_CALLS`
  - Added regression coverage for complex-selector rejection and environment override behavior.
- Extension bundle compatibility hardening:
  - Added a bundle-contract test to ensure `TemplateCodeEditor` does not import `next/dynamic`, preventing extension build regressions in non-Next runtimes.
- Media search remediation regression coverage:
  - Added backend search-contract tests verifying `/api/v1/media/search` forwards `boost_fields` and relevance ordering changes under field-weight differences.
  - Added frontend integration coverage for metadata-mode constrained search path serialization and metadata-result snippet rendering.
  - Added frontend integration coverage for `ViewMediaPage` no-results recovery wiring (`clear search`, `clear filters`, `quick ingest` event dispatch).
  - Added/confirmed request-churn guard coverage for debounced rapid typing with active filters.

### Changed

- OpenAI OAuth runtime retry semantics in provider call paths:
  - Chat, embeddings, and audio OpenAI OAuth `401` handling now force-refreshes once and retries once.
  - If refresh/retry fails, handlers now propagate the original auth-class error (strict plan) instead of converting to reconnect-required payloads.
- OpenAI OAuth observability:
  - Added `byok_oauth_401_retry_total{provider,outcome}` outcome instrumentation for chat, embeddings, and audio retry flows.
- OpenAI OAuth endpoint contract hardening:
  - OAuth authorize tests now require and verify configured redirect URI propagation in the generated authorization URL.
- Workspace Playground layout and interaction model:
  - Refined shell hierarchy and status signaling.
  - Converted empty-state examples into actionable prompt chips that seed composer input.
  - Reduced composer control clutter while preserving mode/model/advanced controls.
  - Kept composer anchored at the viewport bottom with transcript scroll region above it.
  - Improved center-pane width reflow as sidebars collapse (`comfortable`/`expanded`/`full` behavior).
  - Removed residual max-width caps that left visible unused right-side space.
- Storage indicator clarity and policy:
  - Updated header copy to `Capacity Payload ... | Account ... | Browser ...` with clearer tooltip wording.
  - Replaced hardcoded 5 MB payload budget with env-configurable workspace payload budget:
    - `VITE_WORKSPACE_STORAGE_PAYLOAD_BUDGET_MB`
    - `NEXT_PUBLIC_WORKSPACE_STORAGE_PAYLOAD_BUDGET_MB`
  - Updated payload estimation to include both monolithic and split-key workspace storage entries.
- Workspace persistence efficiency/safety:
  - Persisted chat sessions now retain the most recent 250 messages per workspace.
  - Oversized server-backed artifact payloads are truncated/stripped in local persistence while preserving server-backed references.
- Characters manager table density styling:
  - Refactored Ant Design table density selectors to shared `.ant-table-cell` targeting and centralized common vertical alignment for easier maintenance.
- Backend quota sourcing:
  - User profile quota assembly now prefers live storage metrics from `calculate_user_storage(...)` for `storage_used_mb` and `storage_quota_mb`, with fallback to stored user values on failure.
- Quick Chat guide/tutorial behavior:
  - Tutorial registry lookups now support an explicit suppression bypass for call sites that need route-scoped tutorial discovery outside options-runtime defaults.
  - Browse Guides per-page tutorial lookup now opts into this explicit bypass for sidepanel-hosted Quick Chat.
  - Workflow-card parsing now treats `routeLabel` as optional and derives fallback labels from route paths when omitted.
  - Quick Chat workflow-card settings hint text now matches validation semantics (`title/question/answer/route` required; `id/routeLabel/tags` optional).
- Structured-output parser documentation:
  - Added module/function docstrings in `tldw_Server_API/app/core/LLM_Calls/structured_output.py` clarifying candidate parsing order and strict/lenient semantics for shared endpoint and claims parsing paths.
- Request core transport hardening:
  - Absolute `http(s)` request targets are now blocked by default unless their origin is explicitly included in `absoluteUrlAllowlist`.
  - Absolute URL requests now always skip auth injection at the core helper level (not only in background-proxy fallback paths).
  - Multi-user token refresh retry logic is now bypassed for forced no-auth absolute URL requests.
- HTTP client egress hardening:
  - Egress policy evaluation now supports passing pre-resolved IPs and returning resolved IPs for callers that need consistent host checks.
  - HTTP client retry/redirect loops now maintain a per-request DNS pin cache so subsequent checks for the same host reuse the initial resolved IP set.
- Media search backend relevance/scoping behavior:
  - `/api/v1/media/search` now threads `boost_fields` into DB search execution instead of silently ignoring weights.
  - SQLite relevance sort now applies weighted BM25 scoring when `boost_fields` are supplied.
  - PostgreSQL relevance sort now applies explicit weighted `ts_rank(...)` scoring when `boost_fields` are supplied.
  - Metadata search (`/api/v1/media/metadata-search`) now applies optional standard constraints server-side before pagination (`q`, `media_types`, include/exclude keywords, date range, sort).

### Removed

- No removals in this session.

### Fixed

- Fixed OpenAI OAuth retry behavior drift from design by enforcing strict original-auth-error propagation after failed refresh+retry in chat, embeddings, and audio paths.
- Fixed OpenAI OAuth endpoint test contract drift by aligning redirect URI requirements and assertions for both SQLite and PostgreSQL endpoint suites.
- Fixed missing frontend linkage for OpenAI OAuth account controls in model settings by wiring API client methods, route guards, and action buttons.
- Fixed workspace chat pane width reclaim issues when side panes were collapsed.
- Fixed storage usage ambiguity by separating workspace payload budget, account quota usage, and browser-origin storage usage in the UI.
- Fixed Quick Chat pop-out context loss where docs-mode and Browse Guides used `/quick-chat-popout` instead of the originating page route.
- Fixed Browse Guides `Tutorials for this page` empties in sidepanel-hosted Quick Chat by enabling targeted route lookup for tutorial cards.
- Fixed workflow-card validation/documentation mismatch by accepting valid cards that omit `routeLabel`.
- Fixed an SSRF-adjacent request flow in shared request-core by enforcing default-deny absolute URL policy and explicit allowlist gating.
- Fixed DNS rebinding exposure in server-side outbound HTTP by enforcing single-resolution IP pinning per host within a request lifecycle.
- Fixed a watchlists XPath selector DoS risk by enforcing complexity limits on user-controlled selectors before compile/evaluation.
- Fixed extension build/runtime compatibility for watchlist template editing by replacing `next/dynamic` usage in `TemplateCodeEditor` with `React.lazy` + `Suspense`, unblocking `quick-chat-guides-tutorials.spec.ts` Playwright runs.
- Fixed media-search advanced controls drift where `boost_fields` UI controls had no backend relevance effect.
- Fixed metadata-mode pagination/total-authority drift by enforcing server-side standard constraints before result pagination.
- Fixed `ViewMediaPage` no-results recovery contract by wiring clear-search, clear-filters, and quick-ingest action dispatch through the page-level flow.

## [0.1.22] 2026-02-22

### Added

- Quick Chat helper documentation-assistant expansion:
  - Added a docs-focused Q&A workflow path for project-documentation guidance.
  - Added/expanded pre-written workflow Q&A cards for guided “how do I do X?” discovery.
  - Added per-page `Tutorials for this page` section in Quick Chat Browse Guides (distinct from Q&A cards) with start/replay/locked states.
  - Added strict-scope docs profile defaults for RAG Q&A (`media_db` + `project_docs`) with scope controls in Settings (`quickChatStrictDocsOnly`, `quickChatDocsIndexNamespace`, `quickChatDocsProjectMediaIds`).
- Guided tutorial rollout (P1 routes) available from Help modal + Quick Chat Browse Guides:
  - `/prompts` (`prompts-basics`)
  - `/evaluations` (`evaluations-basics`)
  - `/notes` (`notes-basics`)
  - `/flashcards` (`flashcards-basics`)
  - `/world-books` (`world-books-basics`)
  - Legacy alias routing support for `/options/*` tutorial entry paths.
- New tutorial selector/test contracts:
  - Evaluations: stable tutorial target anchors for page title, tabs, create button, list/detail cards.
  - World Books: stable tutorial target anchors for shell, search/filters, table, new/import actions.
- Workspace Playground context controls:
  - Added option to include full file contents in chat context for tasks like synopsis/summarization questions.
- Validation/test assets:
  - Added dedicated Quick Chat tutorials validation spec and expanded tutorial/registry/unit coverage.
  - Added manual QA checklist and PR/release notes for the P1 tutorials rollout.
- Published docs IA and release-notes additions:
  - Added curated User Guides taxonomy under published docs (`Server`, `WebUI_Extension`, `Integrations_Experiments`) with updated guide index routing.
  - Added published release notes page (`Docs/Published/RELEASE_NOTES.md`) and wired it into docs nav.
  - Added targeted Playwright validation coverage updates for character selection/default bootstrap and options first-run onboarding contracts.

### Changed

- Workspace Playground conversation surface behavior:
  - Page now extends downward with conversation growth up to a max threshold, then switches to scrollable conversation behavior.
- Character preview UX:
  - Character preview modal now shows full description and full tag set rather than obscured/truncated content.
- Options first-run UX test contracts:
  - Updated Playwright coverage to align with onboarding-first shell and current landing-hub “Start Chatting” flows.
- Documentation/user-guide coverage:
  - Added/updated guidance on Quick Chat docs assistant usage, tutorial discovery, and editing pre-written workflow/Q&A cards.
- Documentation cross-link normalization for published docs:
  - Repointed published guide/API/code-documentation links from non-published paths to published equivalents.
  - Replaced source-file local path links that do not publish in MkDocs with stable GitHub source links where appropriate.
- MkDocs nav completeness updates:
  - Added previously orphaned published pages to nav (`Watchlists API`, `VoiceAssistant Module`, `Doc Researcher Features`, `Generated Files Storage Code Guide`, `Sidecar Workers.template`, `Firecracker Host Checklist`).
  - Added explicit “how to add/edit tutorials” developer workflow and “how to edit pre-written workflow cards” user workflow documentation.

### Removed

- No removals in this session.

### Fixed

- Fixed free-floating notes modal open behavior in WebUI/extension where the modal would open then shrink to minimum size.
- Fixed character-page pagination instability that could jump/skip back to page 1.
- Fixed character image rendering in both character grid cards and selected character detail views.
- Fixed character list response handling by normalizing list envelopes (`items`, `characters`, `results`, `data`) to prevent missing-character selector states.
- Fixed default-character bootstrap behavior in Options Playground so server defaults preselect correctly and manual override persists across reload.
- Fixed Playwright flow instability around modern onboarding/tutorial overlays and drawer interception in character-selection scenarios.
- Playwright validation hardening completed with targeted suite passing:
  - `playground-character-selection.spec.ts` (green)
  - `options-first-run.spec.ts` (green)
  - `quick-chat-guides-tutorials.spec.ts` + `page-review.spec.ts` + `options-first-run.spec.ts` combined run (`68 passed`)
- Media ingestion batch-processor shim resolution: `process_batch_media` now detects stale endpoint wrapper caches and prefers the live core audio/video processor callable when wrappers are out of sync.
- Restored order-independent behavior for MediaIngestion_NEW regression tests that monkeypatch core processors (claims toggle integration and metadata/pre-check contract paths) by preventing fallback to real network/file audio processing during those tests.
- Dictation reliability and diagnostics across WebUI `/chat` and extension sidepanel:
  - Hardened extension dictation fallback E2E by forcing taxonomy-classified server STT failures through the extension upload transport path.
  - Added `/chat` integration coverage for dictation mode routing (`server` vs `browser`) and transcript insertion behavior.
  - Added sanitized dictation diagnostics event schema (`tldw:dictation:diagnostics`) with explicit privacy guarantees (no transcript/prompt/audio payload content).
  - Fixed STT health false-negatives for non-Whisper providers by making model-status checks provider-aware (`parakeet`, `canary`, `external`, `qwen2audio`, `qwen3-asr`, `vibevoice` vs `whisper` local-model preflight).
  - Changed STT health payload semantics to include `usable` and `on_demand`, and updated Whisper `warm=true` behavior to mark warmed models as ready.
  - Fixed dictation gating in WebUI/extension (`useTldwAudioStatus`) to fail-open for non-Whisper provider readiness probes so dictation is not disabled when server transcription remains usable.
  - Added targeted regression coverage for STT health `usable` semantics and non-Whisper dictation health fail-open behavior (backend pytest + UI Vitest).
- MkDocs strict-build blockers for published documentation:
  - Fixed missing-nav-entry blockers by including all published pages reported as out-of-nav.
  - Fixed broken published links to removed/non-published `User_Guides` and `Development` paths.
  - Fixed stale table-of-contents anchors (`#...--...`) that no longer matched generated heading IDs.
  - Strict build now reports zero missing-nav and zero broken-anchor info warnings in the docs scope.

## [0.1.21] 2026-02-21

### Added

- New security and regression tests for:
  - Scheduler payload format/ref validation and legacy compatibility behavior.
  - Web dedupe JSON persistence and controlled legacy migration.
  - Placeholder-service guardrails and route isolation.
  - Loguru formatting guardrail.
- Operations runbook documenting secure defaults, compatibility flags, and migration steps.
- Added a startup/CI route guard that fails fast when duplicate `(path, method)` routes are registered.
- Added regression tests for duplicate-route detection, CORS guardrails, ULTRA_MINIMAL health routing, and OpenAPI CORS behavior.
- Skills
  - End-to-end Skills API workflow tests covering create, list/get, versioned update with supporting-file add/remove, execute preview, context payload, export, zip re-import, delete, and seed flows.
  - Seed endpoint integration test coverage for idempotency (`overwrite=false`) and overwrite restoration (`overwrite=true`).
  - Deterministic unit tests for built-in skill seeding: recursive directory copy (including nested files), no-overwrite preservation, and overwrite replacement behavior.
- Admin Backup Bundles
  - Added API contract coverage for admin bundle import error detail shapes:
  - `restore_failed` responses must return structured `detail` objects (`error_code`, `message`, optional `rollback_failures`).
  - Standard import validation failures (for example checksum mismatches) must continue returning string `detail`.
- Web UI/Extension UX audit gating and regression coverage:
  - Added Stage 2 route-contract smoke spec for audited navigation destinations.
  - Added Stage 3 rendering-resilience smoke spec for max-depth, template-leak, and retry/timeout assertions.
  - Added Stage 4 mobile-sidebar and accessibility smoke specs, plus Axe high-risk route matrix coverage.
  - Added Stage 5 audited-route release gate smoke spec and `e2e:smoke:stage5` script.
  - Added deterministic admin smoke fixture profile/route mocks to remove skip behavior and backend-state dependency.
- UX gate process updates:
  - Added PR checklist items for UX smoke gate, console-budget checks, and WebUI/extension parity validation.
  - Added shared sanitized server-error message utility with correlation-ID log-hint support for user-facing error states.
  - Added dedicated core route identity regression tests for `/`, `/setup`, and `/onboarding-test`.
  - Added media route guard/boundary coverage for `media-multi` and `media-trash` paths.
  - Added knowledge QA golden-layout and interaction guardrails to preserve high-quality search/history UX.
  - Added workspace/playground positive-pattern guardrail tests (Data Tables, Evaluations, Chunking, Workspace desktop layout).
  - Added explicit home theme-toggle control and associated unit/E2E coverage.
- Claims extraction portability hardening (LangExtract-aligned):
  - Centralized claims output parsing and response coercion with strict/lenient modes, fenced-JSON handling, wrapper-key normalization, and structured parse errors.
  - Shared claims runtime configuration and analyze-callback typing modules reused across extraction, ingestion, adjudication, and service paths.
  - New claims telemetry counters for structured output, parsing quality, and fallback/degradation:
    - `claims_response_format_selected_total`
    - `claims_output_parse_events_total`
    - `claims_fallback_total`
  - New claims monitoring dashboard JSON with parse/fallback ratio panels and response-format selection visibility.
  - New claims regression coverage for response-format contracts, strict/lenient API behavior, fallback resilience, parse-failure telemetry, and config precedence.

### Changed

- Normalized Loguru formatting across tldw_Server_API/app from %-style placeholders to {} style.
- Added CI/test guard to prevent reintroduction of %-style Loguru placeholders.
- Sync client defaults now align with server routes (`/api/v1/sync/send` and `/api/v1/sync/get`) and support configurable auth headers (`Authorization` bearer and `X-API-KEY`).
- Moved local LLM manager initialization out of import-time setup into lifespan startup, with lazy initialization behavior where applicable.
- ULTRA_MINIMAL mode now uses control-plane health endpoints only (`/health`, `/ready`, `/health/ready`) to avoid duplicate route ownership.
- Skills
  - `SkillsService.seed_builtin_skills()` now copies full built-in skill directories recursively instead of recreating skills from `SKILL.md` only.
  - Seed overwrite flow now force-syncs registry state and handles pre-existing soft-deleted rows before copy.
- Admin Backup Bundles
  - Admin bundle create/import concurrency control now uses an atomic non-blocking lock path to fail fast with `409 bundle_operation_in_progress` instead of race-prone check-then-acquire behavior.
  - Bundle import disk-space preflight now checks all real write targets (system temp, upload temp location, and live DB target directories from manifest datasets).
  - `retention_hours` is now enforced for bundle creation: expired bundles are pruned after create within the same bundle scope (`user_id` scoped, including global `None` scope).
  - Bundle import success/dry-run payloads now consistently include `rollback_failures` for schema stability.
- Circuit Breaker
  - Unified admin circuit breaker endpoint: `GET /api/v1/admin/circuit-breakers` with RBAC protection (`admin` role + `system.logs` permission), deterministic sorting, and filters (`state`, `category`, `service`, `name_prefix`).
  - Unified admin circuit breaker response contract with explicit `source` values: `memory`, `persistent`, and `mixed`.
  - Cross-worker HALF_OPEN probe lease coordination in shared registry storage, including lease TTL, cleanup, and release-on-completion behavior.
  - Optimistic-lock conflict observability metric: `circuit_breaker_persist_conflicts_total{category,service,operation,mutation}`.
  - New endpoint test coverage for admin circuit breaker listing, filtering, and authorization behavior.
  - Circuit breaker shared-state persistence now uses bounded merge/retry semantics on optimistic-lock conflicts to avoid dropping local mutations under contention.
  - Circuit breaker operator documentation now includes new env knobs and tuning guidance:
    - `CIRCUIT_BREAKER_REGISTRY_MODE`
    - `CIRCUIT_BREAKER_REGISTRY_DB_PATH`
    - `CIRCUIT_BREAKER_PERSIST_MAX_RETRIES`
    - `CIRCUIT_BREAKER_HALF_OPEN_LEASE_TTL_SECONDS`
  - Monitoring/admin docs now explicitly describe `source="mixed"` as expected when persistence is enabled for active in-process breakers.
  - Circuit breaker unification PRD status updated to reflect implemented state and delivered hardening follow-on work.
- Web UI/Extension parity:
  - Shared `WebLayout` now defaults to collapsed rail on mobile (`<768px`) and opens navigation via header drawer toggle.
  - Shared media-query initialization now reads `matchMedia` on first client render to prevent desktop-rail flash on mobile.
  - Section 2 audited wrong-content routes now resolve to intended content or explicit “Coming Soon” placeholders instead of silent misrouting.
  - Changed settings information architecture to be more navigable, searchable, and less badge-saturated, with tighter route-to-page mapping.
  - Changed settings routing to restore/cover `/settings/ui`, `/settings/image-generation`, and `/settings/image-gen` behavior via proper wrappers/alias handling.
  - Changed guardian settings behavior to show explicit unsupported-endpoint guidance instead of noisy repeated backend failures.
  - Changed admin route behavior so admin sub-routes render route-specific content/placeholder contracts instead of collapsing to Server Admin.
  - Changed admin diagnostics presentation to human-readable units for memory/byte and retry-window values.
  - Changed admin error handling to sanitize implementation details and gate controls when prerequisites are missing.
  - Changed chat disconnected-state messaging to remove redundancy and provide one clear user path.
  - Changed chat agent empty-state/workspace affordances to clarify prerequisites and next steps.
  - Changed chat mobile composer/toolbars to enforce 44x44 touch targets and improve control discoverability.
  - Changed chat/persona language from jargon (`k=n`) to user-facing memory-result wording.
  - Changed `/chat/settings` behavior to canonical redirect (`/chat/settings` -> `/settings/chat`) and aligned strict release-gate expectations.
  - Changed audio route identity so `/tts`, `/stt`, and `/speech` have distinct intended surfaces.
  - Changed TTS/STT/Speech loading lifecycle to include explicit timeout, actionable error states, and retry UX.
  - Changed workspace/playground mobile copy and layout behavior, including Sources tab wording, chunking mobile order, and workflow-editor responsive drawer behavior.
  - Changed workflow editor control semantics with improved labeling/aria clarity and consistent LLM casing.
  - Changed flashcards/quiz/kanban/watchlists/documentation empty/content states for intent clarity and first-use correctness.
  - Changed media/knowledge/characters/chatbooks error states to be recoverable, actionable, and sanitized.
  - Changed core onboarding/layout behavior to improve mobile readability, hide sidebar where appropriate, and clarify ambiguous connection-status wording.
- Accessibility and UX consistency:
  - Standardized dismissible beta-badge behavior in shared settings navigation with persisted hide state (`tldw:settings:hide-beta-badges`).
  - Added explicit labels/tooltips for previously icon-only controls in Document Workspace and Workflow Editor.
- AntD/Markdown modernization:
  - Migrated deprecated AntD usage in shared UI (`Drawer.width`, `Space.direction`, `Alert.message`, `Dropdown.Button`, and notification `message`) to current APIs.
  - Aligned shared markdown dependency stack to ReactMarkdown v10 parity across WebUI and extension (`react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`).
  - Updated shared markdown wrappers for ReactMarkdown v10 API compatibility (styling moved off direct `ReactMarkdown` `className` prop).
- CI gating:
  - Frontend UX gates workflow now runs the Stage 5 audited-route smoke gate before the broad all-pages smoke job.
- Claims extraction/verification internals:
  - Refactored claims engine, ingestion claims, adjudicator, and claims service to use shared runtime config and shared LLM response coercion helpers.
  - Standardized provider `response_format` selection (`json_schema` when supported, `json_object` fallback) with graceful downgrade when unsupported.
  - Extended claims monitoring docs and operations guidance (metrics catalog, parse/fallback alerts, runbook triage and tuning guidance).
  - Tuned parse/fallback alert rules to use ratio + minimum-volume gates for mixed traffic profiles.
  - Updated code documentation and published mirrors for claims parse mode, alignment mode, adaptive throttling, and monitoring behavior.

### Removed

- UI
  - Removed `apps/tldw-frontend/pages/chat/settings.tsx` after replacing with server-side route redirect strategy.
  - Removed duplicate chat disconnected guidance surfaces that previously showed overlapping connection messages.
  - Removed user-visible unresolved template placeholder rendering across audited chat/audio/documentation surfaces.

### Fixed

- Auth/API: deprecated `PUT /api/v1/users/me` now returns `404 User not found` when the backing `users` row is missing, instead of returning a false-success profile payload.
- Test isolation: hardened MediaDB2 `torch` stubs with minimal `Tensor`/`nn.Module` attributes so cross-suite pytest runs no longer fail during SciPy/NLTK import checks.
- fix(audio-ws): make transcribe startup resilient to Nemo probe failures
- Treat Nemo availability probe import errors as non-fatal in `websocket_transcribe`
- Default to Whisper when Nemo probing cannot be resolved at runtime
- Prevent WS startup aborts that caused downstream quota/metrics/concurrency test failures
- Document the fail-safe fallback behavior in the audio streaming protocol docs
- Hardening: Prompts/Sync/Workflows/Services
  - Improved production safety and reliability across prompt collections, sync, workflow placeholders, and ephemeral processing.
  - Documented /api/v1/prompts/collections/* as production-backed, user-scoped endpoints.
  - Enforced and documented strict /api/v1/sync/send entity validation (Media, Keywords, MediaKeywords).
  - Hardened sync error handling: internal failures stay 500; /api/v1/sync/get now fails closed on invalid sync rows instead of silently skipping.
  - Confirmed workflow process_media placeholder kinds (ebook, xml, podcast) return explicit not_implemented.
  - Added and documented ephemeral store controls (EPHEMERAL_STORE_TTL_SECONDS, EPHEMERAL_STORE_MAX_ENTRIES, EPHEMERAL_STORE_MAX_BYTES).
  - Fixed XML placeholder temp-file lifecycle (always cleaned up) and preserved intended HTTP status behavior.
  - Added regression tests for XML cleanup/error paths and rate-limiter type-hint/datetime integrity.
- Fixed several backend reliability and API-behavior issues across Prompt DB lifecycle, sync processing, and service cleanup.
  - Removed import-time async worker startup in prompts DB dependencies; worker lifecycle now starts safely under app runtime.
  - Hardened /sync/send and /sync/get error handling:
    - preserved HTTP exceptions instead of wrapping them into generic 500s,
    - restored correct 400 classification for client validation errors (including disallowed sync entities),
    - prevented silent partial /sync/get responses when invalid sync rows are encountered.
  - Expanded sync conflict timestamp parsing to support ISO-8601 Z, fractional Z, +00 (line 0), and non-UTC offsets (normalized to UTC before LWW comparison).
  - Fixed XML processing temp-file leak by ensuring cleanup on both success and failure paths.
  - Removed deprecated FastAPI 422 fallback usage to eliminate import-time deprecation warnings in exception handling.
  - Added regression coverage for all fixes, with targeted suite passing (69 passed).
- Auth/API: deprecated `PUT /api/v1/users/me` no longer returns a false-success payload when the backing `users` row is missing; it now returns `404 User not found`.
- Regression coverage: added legacy `/users/me` update tests for both missing-row (`404`) and successful update (`200`) paths.
- Test stability: hardened MediaDB2 test `torch` stubs with minimal `Tensor`/`nn.Module` attributes to prevent cross-suite import failures during SciPy/NLTK initialization.
- Security
  - Hardened API key exposure paths:
    - /api/v1/config/docs-info now always returns a safe placeholder key and api_key_configured status.
    - Startup API key logging is masked by default (full key only when explicitly enabled).
  - Hardened scheduler payload handling:
    - External payload storage now uses safe JSON serialization by default.
    - Added strict payload reference validation and payload header bounds checks.
    - Disabled legacy pickle payload deserialization by default.
  - Hardened web scraping dedupe persistence:
    - Dedupe hashes now persist as JSON instead of pickle by default.
    - Legacy pickle hash loading is disabled by default.
  - Isolated placeholder processing services:
    - Placeholder document/ebook/podcast/xml services are now blocked in production-like environments even if enabled.
- Hardened deprecated `GET /api/v1/users/me` so missing-user fallback is only allowed in single-user mode; multi-user now correctly rejects missing backing users.
- Prevented ephemeral-store “unusable key” behavior by rejecting payloads that exceed configured max-bytes before insertion.
- Improved `/api/v1/sync/get` resilience: malformed sync rows are now logged and skipped while valid rows are still returned (partial success instead of full failure).
- Added regression coverage for user fallback rules, sync client route/auth behavior, sync malformed-row handling, and ephemeral-store size-limit enforcement.
- CORS now fails closed when enabled and `ALLOWED_ORIGINS` resolves to an explicit empty list (`[]`); a non-empty explicit origin list is required unless CORS is disabled.
- Startup now rejects invalid CORS configuration when `ALLOWED_ORIGINS` includes `"*"` while credentials are enabled.
- OpenAPI CORS handling no longer reflects disallowed origins.
- `ALLOWED_ORIGINS=""` (empty string) now logs a warning and falls back to local default origins for backward compatibility.
- Security hardening (Scheduler): fixed symlink-path validation bypass so base_path now rejects symlink ancestors (including symlink/child) instead of only direct symlink paths.
- Regression coverage (Scheduler): updated test_security_fixes.py to match current backend detection (pool-based Postgres detection) and async DB mocks (AsyncMock + awaited call assertions).
- Deprecation headers: replaced hardcoded fallback sunset dates with a shared UTC helper (build_deprecation_headers) used by auth, users, and legacy character-chat endpoints, with DEPRECATION_SUNSET_DAYS support and dynamic fallback computation.
- WebSearch Module: improved reliability and diagnostics across aggregation, provider dispatch, and parsing. Aggregate mode now validates LLM configuration (returns `422` when missing and reuses `final_answer_llm` for relevance analysis when provided), Google now correctly handles `google_domain`/`googlehost`, result-language parsing (`lr` with `hl` fallback), and multi-domain blacklist behavior, Kagi endpoint construction and Searx safesearch mapping were corrected, subquery generation/parsing now sanitizes and deduplicates model output, and provider `processing_error` values are surfaced in response `error`/`warnings` instead of being silently dropped. Added regression coverage across unit and integration WebSearch paths.
- Hardened chunked image handling to reject unsupported MIME types and invalid image payloads in large `data:` image paths.
- Changed chunked image processing failure behavior from fail-open to fail-closed, preventing invalid bytes from being treated as valid images.
- Fixed `run_cpu_bound_thread()` so keyword arguments are supported correctly via `functools.partial`.
- Corrected `load_prompt()` semantics for markdown prompts: missing keys now return `None` instead of falling back to the first fenced block.
- Removed `shell=True` usage in CUDA detection (`nvidia-smi` now called with direct subprocess args).
- Added backward-compatible chat dictionary endpoint re-exports for legacy imports/tests.
- Updated telemetry dummy span compatibility (`set_attributes`, broader `record_exception` signature).
- Skills
  - Fixed built-in seed behavior so supporting and nested files are preserved during seeding.
  - Fixed overwrite seeding edge cases where soft-deleted registry rows could prevent seeded skills from being visible after overwrite.
- Admin Backup Bundles
  - Fixed restore failure error reporting so rollback diagnostics are no longer collapsed to generic `import_error` behavior.
  - `restore_failed` import errors now preserve structured rollback context for API consumers.
  - Endpoint import response now properly propagates `rollback_failures` from service results.
  - Retention cleanup now safely skips unreadable/corrupt manifests without crashing bundle creation and keeps ZIP/sidecar cleanup consistent.
- Circuit Breaker
  - AuthNZ integration assertion for circuit breaker `source` is now environment-safe by accepting both `memory` and `mixed` (persistent mode).
- Resolved web-mode extension API runtime failures by guarding `chrome.storage` access and preventing `chrome is not defined`/`chrome.storage` uncaught exceptions.
- Removed unresolved `{{...}}` template leaks from shared UI labels/tooltips on audited routes.
- Hardened shared timeout/retry flows for admin stats and STT/TTS catalog discovery to prevent permanent-loading states.
- Removed temporary Stage 5 warning allowlist (`m5-react-defaultprops-warning`) after root-cause remediation.
- Revalidated audited smoke quality gates after remediation:
  - Stage 5 gate: `11 passed`
  - Full all-pages smoke: `165 expected, 0 unexpected, 0 flaky`
- UI
  - Fixed catastrophic extension-shim/runtime overlay impact on audited routes by driving closeout to `withErrorOverlay: 0` and `withChromeRuntimeErrors: 0` in final smoke artifact.
  - Fixed wrong-content navigation defects by closing route-contract expectations across audited settings/admin/connectors/profile/config destinations.
  - Fixed audited navigation 404 regressions (Section 2 list) to zero for in-scope UX routes.
  - Fixed unresolved template-variable leaks (`{{...}}`) across previously affected chat, audio, and documentation surfaces (`templateLeakRoutes: 0` at closeout).
  - Fixed max-update-depth/infinite-rerender class regressions on critical routes (`maxDepthRoutes: 0`, `maxDepthEvents: 0` in closeout artifact).
  - Fixed permanently-loading skeleton experiences on key admin/audio surfaces via timeout + error + retry state transitions.
  - Fixed mobile interaction issues across prioritized flows (touch-target sizing, toolbar discoverability, responsive parity gaps).
  - Fixed core route identity duplication so home/setup/onboarding-test have distinct purpose and route contracts.
  - Fixed release-readiness reliability with passing gate suite reruns at closeout: Stage 5 (`12 passed`), Stage 6 (`6 passed`), Stage 7 (`4 passed`).
  - Fixed program-level UX closure criteria by completing all nine UX implementation plans and finalizing the overarching oversight plan status to complete.
- Restored `Docs/Design/rich_text_chat_rendering_v1_2026_02_15.md` after an unintended deletion in a prior docs commit.

## [0.1.20] 2026-02-07

### Added

- webui/extension fixes+improvements
  - New Guardian settings page
- **FVA Pipeline (Falsification-Verification Alignment)**: New claim verification enhancement that actively searches for contradicting evidence to provide more robust verification results. Implements the FVA-RAG paper (arXiv:2512.07015).
  - New `CONTESTED` verification status for claims with significant evidence both supporting and contradicting
  - Anti-context retrieval generates counter-queries (negation, contrary, alternative) to find contradicting evidence
  - Adjudication weighs supporting vs contradicting evidence using NLI and LLM-based stance assessment
  - API endpoints: `POST /api/v1/claims/verify/fva` and `GET /api/v1/claims/verify/fva/settings`
  - Configurable via config.txt: FVA_ENABLED, FVA_CONFIDENCE_THRESHOLD, FVA_CONTESTED_THRESHOLD, etc.
  - 9 new Prometheus metrics for observability (falsification triggers, status changes, adjudication scores, timeouts)
  - Budget management to prevent runaway costs on large claim sets
- Speech Playground history now shows metadata (duration, model/voice/provider, params summary) with a detail tooltip.
- History entries now persist STT/TTS params (task, temp, response format, segmentation, speed, split, streaming, mode) so metadata reflects actual runs.
- Global TS typecheck fixed across UI (EPUB viewer/search typings, document chat/store shapes, KnowledgeQA response normalization, MCP path typing, chunking options, safe config typing, xterm ambient types, SpeechPlayground ordering/import issues).
- Implemented TTS history end-to-end:
	- Write path (non-streaming, streaming, jobs) with status, metadata, artifacts, and error handling.
	- Read path: list/detail/favorite/delete endpoints with filters, cursor pagination, total count.
	- Retention: scheduled purge by days and max rows; artifact reference cleanup.
	- Observability: read/write counters and latency histograms (no text logging).
	- Added schema + migrations for tts_history and supporting indexes.
- Added tests:
	- Unit: schema and API list/favorite/delete, q/text_exact behavior.
	- Integration: streaming failure writes history, artifact purge updates history, cursor pagination sanity.
	- Fixed test infrastructure shims for audio/tokenizer/transcription helpers.
- Server/API
  - RAG upgrades: Doc-Researcher features (granularity router, evidence accumulator, evidence chains), batch + resume endpoints, web fallback with query rewrite, retrieval metrics, FlashRank model support.
  - Character chat: per‑chat settings + prompt preview endpoint, greeting picker/inclusion toggle, generation presets, multi‑character turn‑taking, message steering controls, pinned messages pathing.
  - Watchlists: dedup/seen inspect & reset tools; scheduler controls; performance/limits docs.
  - Guardian/Self‑monitoring: new Guardian_DB and API surfaces.
  - ACP sandbox: SSH-enabled runner and bridge; new Dockerfile + entrypoint.
  - New “Skills” framework and Kanban endpoints/modules.

### Changed

- DBs modified
	- Media DB v2: per-user SQLite DB at Media_DB_v2.db (and Postgres equivalent when configured).
- MCP Unified hardening:
  - `/api/v1/mcp/auth/refresh` now requires body-based `refresh_token` payloads (query-token transport rejected).
  - Write-tool idempotency now binds each `idempotencyKey` to the initial argument fingerprint and returns `INVALID_PARAMS` on mismatched replays.
  - Module registry lookups now use concurrency-safe snapshots to prevent `dictionary changed size during iteration` under concurrent module registration churn.
  - Sandbox stream Redis fanout now requires explicit `SANDBOX_WS_REDIS_FANOUT` opt-in (no implicit enablement from global Redis settings).
- Evaluations module hardening:
  - Parallel batch mode now enforces strict fail-fast when `continue_on_error=false` by canceling remaining tasks and stopping new scheduling.
  - Evaluation runner now safely normalizes `metrics` values, including `metrics=None`, across execution and aggregate/stat calculations.
  - RAG pipeline eval runs now use per-run user context for ephemeral vector index creation/cleanup and pipeline calls.
  - OCR-PDF usage accounting now records against the correct limiter namespace (`evals:ocr_pdf`).
  - Access policy aligned: `/api/v1/evaluations/health` remains public, `/api/v1/evaluations/metrics` is authenticated (`EVALS_READ`), and dataset endpoints enforce `EVALS_READ`/`EVALS_MANAGE` consistently.
- Server/API
  - Admin endpoints modularized: tldw_Server_API/app/api/v1/endpoints/admin/* (replaces single admin.py).
  - Audio split: new audio submodule endpoints (tts, tokenizer, streaming, history).
- Web UI/Extension
  - Document Workspace: PDF/EPUB viewers overhauled (virtualized PDF single-page mode, thumbnails, TOC keyboard nav), DocumentPicker modal, richer metadata, TTS panel improvements, retry logic.
  - Knowledge QA: web-search fallback settings, local/server threads, richer history filtering; new “All options” settings section.
  - Playground/Chat UX: composer extracted into components, Notes Dock, greeting picker, pin/steering controls, MCP tool catalog/filter UX.
  - Workflow Editor: dynamic step registry + schema-driven fields, icons, dynamic options; new tests.
  - TTS Playground: multi-voice roles, background job progress UI, presets.
  - ACP Playground: Workspace terminal tab (xterm.js).
  - Extension e2e hardening; pdf.worker exposed via web_accessible_resources.
- Tooling/ops/docs
  - Lint only-changed target and script; large doc set added/updated (PRDs, guides).
  - FlashRank reranker model vendored under models/flashrank with unignore rules.
  - New env vars for ACP sandbox, TTS history, and RAG FlashRank cache/model selection.
- Web Scraping Module
  - Hardened legacy fallback contracts in web_scraping_service.py (line 46) and web_scraping_service.py (line 276).
  - Added explicit fallback metadata (engine, fallback_context) in web_scraping_service.py (line 392) and web_scraping_service.py (line 497).
  - Added predictable fallback max_pages cap for legacy URL Level/Sitemap in web_scraping_service.py (line 340).
  - Preserved request max_pages pass-through in ingest orchestration in web_scraping_service.py (line 721) and web_scraping_service.py (line 772).
  - Added fallback-focused tests in test_legacy_fallback_behavior.py (line 44).
  - Fixed auth header fixture for friendly ingest crawl-flag tests in test_friendly_ingest_crawl_flags.py (line 19) by merging default headers and adding X-API-KEY.

### Removed

### Fixed

- Workspace selector remove handler now uses the imported MouseEvent type instead of the React namespace.
- Audit read paths no longer return empty results on DB failures; `/api/v1/audit/export` and `/api/v1/audit/count` now surface server errors when reads fail.
- Audit fallback replay now quarantines malformed JSONL lines into `audit_fallback_queue.bad.jsonl` instead of silently dropping them.
- Audit export now rejects non-positive `max_rows`, `audit_operation` ignores reserved kwarg collisions safely, and shared-audit migration stats counters now track read/inserted/skipped events correctly.
- CodeQL Bugfixes
- ruff and mypy fixes

## [0.1.19] 2026-01-31

### Added

- Soft delete support for notes/character cards
- Qwen3-STT
- JSON validation utilities with detailed error positioning (line/column information)
- [WebUI] Character generation prompt templates for full and single-field generation
- [WebUI] Flashcard undo functionality with Ctrl/Cmd+Z shortcut
- [WebUI] Media review selection and focus settings
- [WebUI] TldwApiClient methods for character export, restore, and bulk world book operations
- Comprehensive test coverage for Qwen3-ASR, Gemini tools, and character generation
- [WebUI] Documentation updates including PRD for Characters Playground UX improvements, healthcare-focused UX review prompts, and Qwen3-ASR setup guide
- README restructuring with improved formatting and version 0.1.18 release notes
- 70+ new adapters for workflows module
- [WebUI] Added Document Workspace
- [WebUI] Added Writing Playground

### Changed

- Implemented httpx/aiohttp transport adapters with centralized policy enforcement in http_client.
- Added httpx client caching and shutdown cleanup to align with aiohttp lifecycle handling.
- Formalized streaming behavior with first‑byte/idle timeouts and mid‑stream retry support.
- Expanded http_client tests for adapters, cache reuse, and streaming timeout coverage.
- [WebUI] e2e test work

### Removed

### Fixed

- Workspace selector remove handler now uses the imported MouseEvent type instead of the React namespace.

## [0.1.18] 2026-01-29

### Added

- Slides Module
- TTS:
  - Added NeuTTS, PocketTTS (ONNX), EchoTTS, Qwen3-TTS, LuxTTS, VibeVoice-ASR docs; updated streaming/format rules, default voice behavior, and setup guides.
- Moved the tldw_Browser_Assistant project and the tldw-frontent folder into the '/apps/' folder, as moving forward they will share the same base.
  - As a result, new frontend!
- New monorepo development guide, shared UI package scaffold, ambient typings, and testing guide for extension/web UI.
- Image creation API via files

### Changed

- Workflows Module
  - New "llm" step type (distinct from "prompt")
  - MCP tool allowlist and scope validation
  - Stricter approve/reject permission checks
  - Configurable LLM retry cap
- Admin-UI Updates
- New frontend, tldw-frontend
- New Storage API guide, Voice Assistant API (REST & WebSocket), Watchlists API docs, Anthropic Messages API docs, and expanded /llm/models metadata (image backends & filters).
- Wide-ranging documentation additions and edits (OCR backends, image generation, storage, benchmarks, guides, link dumps, examples).
- Kanban: vector search integration, activity logging with filtering, rate limiting on endpoints
- Reading Collections: async import jobs workflow with job monitoring endpoints
- Workflows: LLM step type with MCP tool allowlist and scope validation

### Removed

- Legacy webui

### Fixed

## [0.1.17] 2026-01-19

### Added

- File Artifacts System: Comprehensive implementation of file artifact management with support for multiple export formats (iCalendar, Markdown tables, HTML tables, XLSX, data tables) including export lifecycle management, garbage collection, and validation
- Data Tables Module: Complete backend implementation with LLM-based table generation, async job workers, database schema (tables, columns, rows, sources), REST API endpoints, and export functionality
- Media Ingestion Cancellation: Added cancellation support across audio and video processing pipelines with subprocess monitoring and graceful error handling
- Content Import Preservation: Enhanced database layer to preserve existing metadata during reimport operations with preserve_existing_on_null parameter and improved full-text search with fallback candidates
- File Adapter Registry: Dynamic adapter management system supporting multiple file types with validation, normalization, and export capabilities
- Presentation Templates: New Reveal.js slide templates and CSS styling for presentation generation with bundle export support
- API Enhancements: New endpoints for file artifacts management, data table generation/export/management, and media ingest job listing with async job tracking
- Comprehensive Test Coverage: Integration and unit tests for file artifacts, data tables, media ingestion cancellation, and database operations
- NeuTTS Support
- TTS voice registry

### Changed

### Removed

### Fixed

## [0.1.16] - 2026-01-17 / Broken Bugs

### Added

- Jobs Postgres RLS policy setup now supports `JOBS_PG_RLS_DEBUG` for policy output and `JOBS_PG_RLS_ROLE` role overrides.
- Jobs prune scheduler for retention-based cleanup (env-gated, internal scheduler).
- `CHAT_COMMANDS_ASYNC_ONLY` flag to force async chat orchestration (`achat`) and block sync `chat(...)`.
- Chat command concurrency integration test and PERF-gated p50 latency smoke test.

### Changed

- Jobs Postgres tests now default to the shared per-test Postgres fixture by wiring `JOBS_DB_URL` and ensuring Jobs tables/counters.
- Jobs RLS policy setup uses negotiated Postgres DSNs for compatibility across server versions.
- Sync `chat(...)` now offloads to a worker when invoked from a running event loop (non-streaming).

### Removed

- Legacy `command_router.dispatch_command` path (now raises with migration hint).

### Fixed

- Jobs RLS debug output now reports distinct settings fields without clobbering values.
- Fixing of 200+ bugs

## [0.1.15] - 2026-01-10

### Added

### Changed

- Jobs adapters now ignore legacy read-backend flags; Chatbooks/Prompt Studio are core Jobs only, embeddings read fallback is disabled.
- Documentation updated to reflect core Jobs defaults and the current embeddings execution modes.

### Removed

### Fixed

- Legacy AuthNZ rate limiting now bypasses only when an RG policy is attached, and cancellations propagate correctly in rate limit fallbacks.
- ChaChaNotes shutdown now drains default-character tasks and waits for the executor to prevent SQLite close races (fixes Jobs web UI TTL test segfaults).

## [0.1.14] - 2026-01-06

### Added

- Added tldw-admin react frontend for admin Mgmt of the server. Very much WIP.
- Extended feedback system/schema - Added a unified feedback system (explicit/implicit) across chat and search, integrates message IDs into chat history and streaming,
- introduced API key KDF/key_id,
- added admin effective-config endpoint/UI,

### Changed

- Centralized per-user path utilities for storage safety and consistency
- Migrated ingress rate limiting to Resource Governance (RG), removed SlowAPI decorators
- Enhanced feedback system with explicit endpoint, schemas, and idempotent merge rules
- Expanded chat streaming metadata to include system and assistant message IDs
- Integrated UI feedback across chat and search (rating, source feedback, implicit events)
- Updated documentation and configuration for feedback system and config management
- Comprehensive test coverage for feedback, chat metadata, and UI integration

### Removed

- slowapi usage

### Fixed

- Lots of Bugs

## [0.1.13] - 2025-12-29

### Added

- Next.js WebUI (apps/tldw-frontend)
- admin-ui - Full Admin UI: dashboard, users/orgs/teams, roles & permissions, API keys, jobs, usage analytics, budgets, BYOK, flags, incidents, logs, monitoring panels.
- Content Review: draft editor, sidebar, reattach-source flow, commit/review workflows.
- BYOK improvements: scoped resolution, validation, dashboard and key management.
- Option for review of media prior to ingestion.

### Changed

- Claims module expanded

### Removed

- N/A

### Fixed

- Improved frontend/backend error handling and type safety; more robust API interactions.

## [0.1.12] - 2025-12-20

### Added

- Full Kanban API (boards, lists, cards, labels, checklists, comments, import/export, bulk ops, card linking) with hybrid search (FTS vector).
- Self‑service Organizations & Teams (invites preview/redeem) and org admin flows.
- Billing & subscriptions (plans, checkout/portal, invoices, usage) and Stripe webhook handling.
- BYOK (per‑user and shared provider keys) with admin management and testing.
- TTS providers onboarding and user TTS guide.

### Changed

- Adds a full billing/subscription system (plans, limits, Stripe integration, webhooks), BYOK (per‑user and shared provider keys) with admin tooling, invitations/org/team RBAC, a Kanban module with per‑user DB FTS/vector search, many new endpoints/schemas/repos, DB migrations, audit/auth dependency changes, media visibility, and extensive docs/config updates.

### Removed

- A sense of failure.

### Fixed

- 500bugs

## [0.1.11] - 2025-11-27

### Added

- Guidance on stress testing chat server

### Changed

- RAG Documentation

### Removed

### Fixed

## [0.1.10] - 2025-11-27

### Added

- ChaChaNotes health snapshot surfaced in `/api/v1/health` to monitor init attempts/failures and cache state.
- MLX local provider scaffolding (Apple Silicon): adapters admin lifecycle endpoints, metrics parity, and config keys/tests with non-Apple skips.
- `LLM_MLX` extra in `pyproject.toml` to install `mlx-lm`/`mlx` for Apple Silicon users.
- Config-driven llama.cpp handler: `LLMInferenceManager` now constructs `LlamaCppHandler` when `[LlamaCpp]` is enabled in `config.txt` or via env, and `/llamacpp` endpoints are wired to the managed handler.
- ChaChaNotes schema v10 adds conversation metadata (state with `in-progress` default/backfill, topic labels, clusters) plus backlinks on notes (`conversation_id`, `message_id`) with covering indexes and SQLite/Postgres migrations.
- Templated hierarchical chunking for incoming documents/emails across `/api/v1/media/process_*` endpoints, including TemplateClassifier-based auto-selection of chunking templates and optional section trees.
- Streaming chunker/runtime helpers now honor shared chunking options via `prepare_chunking_options_dict`/`apply_chunking_template_if_any` for consistent behavior across document, PDF, video, audio, ebook, and email processing.
- User-facing documentation for templated chunking (`Templated_Chunking_Incoming_Documents_HowTo.md`) and the Project 2025 RAG workflow guide for policy/document ingestion.
- Chat diagnostics endpoints: `GET /api/v1/chat/queue/status` and `GET /api/v1/chat/queue/activity` exposing queue metrics and recent job activity, RBAC-gated to `system.logs` in multi-user mode.

### Changed

- Conversation title search now applies global BM25 normalization so pagination returns stable, deterministic ordering across the entire result set.
- Chunking engine improvements for streaming text and Markdown: better whitespace handling for word/semantic/token chunking and promotion of bold-only headings into hierarchical subsections under their parent section.
- ChaChaNotes dependency now ensures per-user DB directories are created, optional `message_metadata` is initialized, and default-character warmup tasks are tracked so the health snapshot accurately reflects warm starts.
- Llama.cpp integration: `LLMInferenceManager` logs model-directory creation failures instead of silently swallowing them, and `/llamacpp` endpoints resolve the manager from `app.state.llm_manager` (falling back to the module-level instance) with a clear 503 when not configured.
- Workflows and scheduler workflow routers are always mounted (without an `/api/v1` prefix) inside minimal/test apps so tests and tooling can call them consistently.

### Fixed

- ChaChaNotes warmup no longer leaves orphaned default-character tasks; background tasks are tracked and cleaned up when complete, improving shutdown and health reporting.
- Visual document ingestion from audio/video analysis now persists slide/visual artifacts via a thread executor, avoiding event-loop blocking during heavy analysis.
- MLX local provider concurrency: `MLXSessionRegistry.session_scope` snapshots the semaphore per context so dynamic concurrency updates cannot corrupt in-flight sessions.
- Media re-chunking for documents and emails remains best-effort but now logs failures at debug level instead of silently swallowing errors, making template issues easier to diagnose.
- Async chunker and template processor now handle multi-operation stages safely and preserve whitespace between overlapping chunks for all space-delimited methods.
- `/api/v1/health` now logs ChaChaNotes snapshot failures and resource-governance policy file read errors while still reporting a degraded health state instead of failing the endpoint.
- Chat queue status/activity endpoints avoid shadowing FastAPI's `status` module and enforce RBAC correctly, so authentication/authorization failures return the intended HTTP codes instead of spurious 500s.

## [0.1.9]

### Added

- ChaChaNotes health snapshot surfaced in `/api/v1/health` to monitor init attempts/failures and cache state.

### Changed

- ChaChaNotes dependency now initializes in a dedicated executor with WAL/busy-timeout tuning and background default-character creation; request path reduced to cache lookup health probe.
- Startup warms the single-user ChaChaNotes instance to avoid first-request blocking; shutdown now closes cached instances and stops the ChaChaNotes executor to prevent lingering threads.

### Removed

### Fixed

## [0.1.8] - 2025-11-22

### Added

- Auto-streaming for large audit exports exceeding configured threshold
- CSV streaming support for audit exports
- Model discovery for local LLM endpoints
- Audit event replay mechanism for failed exports
- Enhanced HTTP error handling for DNS resolution failures
- SuperSonicTTS support setup script
- STT:
  - `get_stt_config()` helper in `config.py` to centralize resolution of `[STT-Settings]` for all STT modules.
  - Documentation for `speech_to_text(...)` (segment-based) and `transcribe_audio(...)` (waveform-based) as the two canonical STT entrypoints, including guidance on error sentinel handling.

### Changed

- Audio:
  - Replace Parakeet-specific transcriber/config usage with unified UnifiedStreamingTranscriber/UnifiedStreamingConfig; add _LegacyWebSocketAdapter to adapt legacy WS to unified handler; defer imports and update tests to use unified stubs.
  - Move desktop/live audio helpers (LiveAudioStreamer, system-audio utilities) into `Audio/ARCHIVE/Desktop_Live_Audio_Samples.py` so core STT modules no longer depend on optional PyAudio/sounddevice at import time.
- Audit:
  - Add config-driven auto-stream threshold, support streaming for json/jsonl/csv, force streaming when max_rows exceeds threshold; CSV streaming generator; non-stream export caps; API-key hashing; fallback JSONL queue with background replay task; tests for streaming and replay.
- LLM:
  - Add local model discovery (short timeouts, TTL cache, candidate endpoints), get_configured_providers_async and integrate async provider loading into startup and web UI config; provider payloads include is_configured and endpoint_only.
- TTS
  - WAV output now buffered and deferred until finalize with in-memory threshold and disk spill; StreamingAudioWriter.__init__ adds max_in_memory_bytes; tests validate spill and finalize behavior.
- Web Scraping
  - Use defusedxml, broaden sitemap parse error handling, add test-mode egress bypass, add conditional process_web_scraping_task import/export, and preserve HTTPException semantics in ingestion endpoint.
- Tests
  - Extensive test updates (unified WS stub, fake HTTP client for RSS, env snapshot/restore, admin override fixtures, watchlists full-app fixture, connectors pre-mounting); CI embedding cache key changed to a static key.
  - STT unit tests for Parakeet/Qwen2Audio `return_language` branches now exercise the provider branches directly and avoid unintended Whisper fallbacks by normalizing file-path arguments.

### Removed

- Hopes, Dreams.

### Deprecated

- Efficiency.

### Fixed

- Improved WebSocket disconnect handling
- Consistent error handling in session cleanup and web ingestion
- Better network error resilience with graceful fallbacks
- Add _is_dns_resolution_error detection and mark DNS resolution errors non-retriable (DNSResolutionError signal); tests verify DNS errors are not retried while other network errors follow retry policy.
- My life.

## [0.1.6] - 2025-11-14

### Fixed

- HTTP-redirect loop
- test bugs

### Added

- Option for HTTP redirect adherence in media ingestion endpoints added in config.txt

## [0.1.5] - 2025-11-13

### Fixed

- Ollama API system_prompt
- Other stuff

### Added

- Updated WebUI
- Added PRD/initial work for cli installer/setup wizard
  - Auto-title notes
- Notes Graph CRUD
- Documentation/PRDs
- (From Gemini) New Chatbook Tools: Implemented a suite of new tools for Chatbooks, including sandboxed template variables for dynamic content in chat dictionary replacements, user-invoked slash commands (e.g., /time, /weather) for pre-LLM context enrichment, and a comprehensive dictionary validation tool (CLI and API) to lint schemas, regexes, and template syntax.

## [0.1.4] - 2025-11-9

### Fixed

- Numpy requirement in base install
- Default API now respected via config/not just ENV var.
- Too many issues to count.

### Added

- Unified requests module
- Added Resource governance module
- Moved all streaming requests to a unified pipeline (will need to revisit)
- WebUI CSP-related stuff
- Available models loaded/checked from `model_pricing.json`
- Rewrote TTS install/setup scripts (all TTS modules are likely currently broken)

## [0.1.3.0] - 2025-X

### Fixed

- Bugfixes
-

## [0.1.2.0] - 2025-X

### Fixed

- Bugfixes

## [0.1.1.0] - 2025-X

### Breaking

- Prometheus scraping for MCP metrics now requires authentication with the `system.logs` permission; `MCP_PROMETHEUS_PUBLIC` no longer enables public access, is deprecated, and will be removed. Migration: update Prometheus scrape configs to send a Bearer token (API key or JWT) that includes `system.logs` (see `Docs/Deployment/Monitoring/Metrics_Cheatsheet.md` migration note and scrape_config example).

### Features

- Version 0.1

### Fixed

- Use of gradio
