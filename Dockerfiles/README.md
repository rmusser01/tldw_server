# Docker Compose & Images

This folder contains the base Compose stack for tldw_server, optional overlays, and worker/infra stacks. All commands assume you run from the repo root.

For a public production deployment, use
[`Docs/Deployment/Production_Reference_Deployment.md`](../Docs/Deployment/Production_Reference_Deployment.md)
and `Dockerfiles/docker-compose.production.yml`. The quickstart, host-storage,
and proxy overlays below are non-production examples.

The production monitoring companion is
`Dockerfiles/Monitoring/docker-compose.production.yml`. It joins the reference
stack's private edge network and binds all operator UIs to host loopback. The
similarly named `docker-compose.monitoring.yml` is a legacy non-production
overlay.

## Base Stack

- Public single-user file: `Dockerfiles/docker-compose.single-user.yml`
- Public multi-user file: `Dockerfiles/docker-compose.multi-user-postgres.yml`
- Shared WebUI overlay: `Dockerfiles/docker-compose.webui.yml`
- Legacy base file: `Dockerfiles/docker-compose.yml`
- Services:
  - Single-user: `app` (FastAPI), `redis`
  - Multi-user: `app` (FastAPI), `postgres`, `redis`
- Start (single-user + WebUI):
  - `make setup-docker-single`
  - `make start-docker-single`
  - `make verify-docker-single`
  - First start in `single_user` mode auto-generates a secure `SINGLE_USER_API_KEY` if missing/placeholder and runs `AuthNZ.initialize --non-interactive` only when `/app/Databases/.authnz_initialized_single_user` is absent in the attached Docker volume.
  - To prepare the host configuration separately, run `make quickstart-docker-bootstrap`. It publishes the whole env file with owner-only permissions. Fresh single-user keys use the same format as the setup wizard. An existing legacy key is retained. For production, migrate it or explicitly set `TLDW_ALLOW_LEGACY_SINGLE_USER_KEY=true` for a qualifying existing key.
  - If that marker exists in the volume, AuthNZ initialization is skipped on container restart; it runs again only if the volume is replaced or the marker is removed.
- Start (multi-user, Postgres users DB):
  - `export ADMIN_USERNAME=tldw-admin`
  - `export ADMIN_PASSWORD="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"`
  - `make setup-docker-multi`
  - `make start-docker-multi`
  - `make verify-docker-multi`
- Logs and status:
  - `docker compose -f Dockerfiles/docker-compose.single-user.yml ps`
  - `docker compose -f Dockerfiles/docker-compose.single-user.yml logs -f app`

## Persistence and Backups

- Default quickstart persistence uses Docker named volumes, not repo-local folders.
- `app-data` backs `/app/Databases`, which includes the default SQLite AuthNZ DB, per-user databases, first-run marker files, vector stores, and filesystem-backed uploads such as `Databases/user_files`.
- `models-data` backs `/app/models`, where local embedding models, FlashRank and Whisper are downloaded. It survives recreating the container and holds nothing that cannot be downloaded again. `docker-compose.production.yml` has no such volume, so its API downloads these again after it is recreated. Models that use another cache (Parakeet, cross-encoder rerankers and KittenTTS) are still downloaded again with every file.
- No nested named volume is mounted under /app/Databases/user_databases. The legacy `docker-compose.yml` is the exception: it keeps that folder in `chroma-data`. Stay with the file you started with, or the per-user databases will seem to be missing.
- `postgres_data` and `redis_data` back the bundled Postgres and Redis services.
- In the single-user profiles, the container keeps its private bootstrap configuration in `/app/Databases/.single-user.env` on the application data volume. Retain that volume across restarts and container recreation to keep the generated API key. The host-storage profile keeps the same file at `docker-data/app/.single-user.env`. Protect backups as credentials.
- An explicit valid `SINGLE_USER_API_KEY` passed by Compose rotates the stored key. With an unset key or the default `change-me`, the entrypoint reuses the stored key. An explicitly configured in-container `TLDW_ENV_FILE` selects the authoritative bootstrap file, including subsequent operator edits. Mount its containing directory writable so the entrypoint can publish owner-only updates by rename. The host `--env-file` used for Compose interpolation is separate.
- Before replacing an older container whose generated key exists only in its writable layer, copy its bootstrap file into the mounted data directory. Run the following against that container before `up --force-recreate` or `down`. The new entrypoint also adopts the old file when it is available on first start.

  ```sh
  docker compose -f Dockerfiles/docker-compose.single-user.yml exec app sh -c \
    'test -e /app/Databases/.single-user.env || install -m 600 /app/tldw_Server_API/Config_Files/.env /app/Databases/.single-user.env'
  ```
- `docker compose down` keeps named volumes. `docker compose down -v` deletes them and will remove the persisted databases, user files, and vector stores.
- If you want host-visible storage for easier inspection or external backups, use `Dockerfiles/docker-compose.host-storage.yml` instead of the default compose file:
  - `docker compose --env-file tldw_Server_API/Config_Files/.env -f Dockerfiles/docker-compose.host-storage.yml up -d --build`
  - Optional WebUI: `docker compose --env-file tldw_Server_API/Config_Files/.env -f Dockerfiles/docker-compose.host-storage.yml -f Dockerfiles/docker-compose.webui.yml up -d --build`
- The host-storage variant writes under `docker-data/` in the repo root and is optional; the default named-volume quickstart remains the recommended first path. Downloaded models go to `docker-data/models`.
- On Linux, give the host-storage folders to the API's user (uid 10001) before the first start, and `docker-data/models` before the first start after an upgrade. Docker otherwise creates them as root and the API cannot write to them. Docker Desktop needs no such step.

  ```sh
  mkdir -p docker-data/app docker-data/user_data docker-data/models
  sudo chown 10001:10001 docker-data/app docker-data/user_data docker-data/models
  ```

### Permission denied under `/app/Databases/user_databases`

Images before TASK-18705 had no `user_databases` folder, so Docker created `docker-compose.yml`'s `chroma-data` volume as
root and the API (uid 10001) could not store anything in it or did not start. Rebuild the image and recreate the
container. In both commands below, use the same `-f` files, `--env-file` and exported variables as you normally do:

```sh
docker compose -f Dockerfiles/docker-compose.yml up -d --build
```

Docker then gives an **empty** volume to the API's user. It leaves a volume with files alone, for example one that a
worker running as root has written to. If the error stays, change the owner in place. This keeps all data:

```sh
docker compose -f Dockerfiles/docker-compose.yml run --rm --no-deps --user root --entrypoint chown app \
  -R appuser:appuser /app/Databases/user_databases
```

The workers of `docker-compose.embeddings.yml` run as root and mount the same volume. While you use them, the error can
return for a user whose first document a worker has embedded; repeat the command then.

### Existing PostgreSQL 18 volumes

The bundled PostgreSQL 18 images store the cluster at
`/var/lib/postgresql/18/docker`. Compose mounts its parent, `/var/lib/postgresql`.
The base, multi-user, standalone and production files use `postgres_data`, CI
uses `postgres_data_ci`, the pgvector stack uses `pg_data`, and host storage uses
`docker-data/postgres`. An explicit `PGDATA` or PostgreSQL `data_directory`
setting can change the actual path.

**Locate the original cluster before recreating an existing container.** Older
files mounted only `/var/lib/postgresql/data`. Some PG18 entrypoints refuse that
mount on first startup. An installation that did start may have its cluster in
the image's anonymous parent volume, or in the child mount when `PGDATA` was
set explicitly. An empty named volume or bind directory can coexist with a full
anonymous volume.

1. Record the original container, image ID, mount names and paths. While it is
   running, query the actual data directory and system identifier with a database
   administrator account. Match the directory to the **longest** enclosing mount
   destination. For example, a cluster at `/var/lib/postgresql/18/docker` has
   relative path `18/docker` inside the parent volume. A cluster at the root of
   a child mount has relative path `.`.

   ```sh
   docker inspect --format '{{.Image}}' "$old_container"
   docker inspect --format '{{range .Mounts}}{{printf "%s\t%s\t%s\t%s\n" .Type .Name .Source .Destination}}{{end}}' "$old_container"
   docker exec "$old_container" psql -X -U "$db_admin" -d postgres -c 'SHOW data_directory' -c 'SELECT system_identifier FROM pg_control_system()'
   ```

2. Stop application writers and jobs. Take and verify a backup of the databases
   and roles on separate storage, then stop PostgreSQL cleanly. Keep the old
   container, its image and every original mount. For an anonymous volume, record
   its exact Docker name and keep a reference to it in a uniquely named stopped
   container before changing the stack.

   ```sh
   docker volume inspect "$old_volume"
   docker create --name "$hold_container" --network none --pull never --entrypoint true \
     --mount "type=volume,src=$old_volume,dst=/var/lib/postgresql,readonly" "$old_image"
   ```

   If the original container is gone, inspect the remaining candidates from
   `docker volume ls`. Determine their layout by mounting them read-only with
   the original image and a shell entrypoint. Look for a cluster's `PG_VERSION`
   **and** `global/pg_control`, including at the volume root, `18/docker`, or
   the location used by an explicit `PGDATA`. Use `pg_controldata` from the
   matching major version to check its identifier. If its identity is uncertain,
   start a **copy** in isolation and check known application records before
   choosing it. If the data directory was in the container's writable layer,
   retain that container and take a logical backup or recover its files before
   replacing it.

3. For a cleanly stopped PG18 cluster with its files on one mount, copy into a
   **new, empty** volume or bind directory. Specify the real source and
   destination with Docker's `--mount` syntax. For example, a named source is
   `type=volume,src=<exact-old-volume>,dst=/source,readonly`, and a bind source
   is `type=bind,src=<absolute-old-path>,dst=/source,readonly`. Create the
   destination separately and set `target_mount` to
   `type=volume,src=<new-volume>,dst=/var/lib/postgresql` or the equivalent bind
   mount. Run the copy with the original PG18 image to preserve numeric
   ownership, permissions and links.

   ```sh
   docker run --rm --network none --pull never --user 0 --entrypoint sh \
     --mount "$source_mount" --mount "$target_mount" \
     -e SOURCE_REL="$source_relative_path" "$old_image" -eu -c '
       src="/source/$SOURCE_REL"
       target=/var/lib/postgresql
       test "$(cat "$src/PG_VERSION")" = 18
       test -s "$src/global/pg_control"
       test ! -e "$src/postmaster.pid"
       test -z "$(ls -A "$target")"
       mkdir "$target/18"
       cp -a "$src" "$target/18/docker"
     '
   ```

   This copy uses the image-default data directory. Remove any old `PGDATA`
   override for the new container, or copy to the directory that the override
   selects inside the mounted parent. External tablespaces, WAL directories
   and configuration files need their own verified copies and mounts before
   startup. A different major version requires a tested `pg_upgrade` or a
   logical dump and restore into a fresh cluster with the required extensions.

4. Start the copy under a unique container name with `--network none`, the
   target mount, and the original PG18 image and extensions. Check the system
   identifier against the source for a physical copy. Verify the expected
   databases, roles, extension versions and application rows. Stop the test
   container before giving Compose access to the same storage.

   For a named destination, map the profile's logical volume to the recovered
   volume with a Compose override. For example, the standalone profile accepts
   the following override. For host storage, set the service's bind source to
   the new absolute directory at the same container target.

   ```yaml
   volumes:
     postgres_data:
       external: true
       name: your-verified-recovered-volume
   ```

   Render the selected files with `docker compose ... config`, start the
   PostgreSQL service alone, and repeat the database checks before restarting
   writers. Keep the original storage and verified backup through cutover.
   `down -v`, `rm -v` and volume pruning can destroy recovery data.

## Overlays & Profiles

The overlays in this section are non-production customization examples. They do
not replace the standalone production reference profile, its offline preflight,
or its restore-backed rollback.

- Legacy production-named overrides (non-production): `Dockerfiles/docker-compose.override.yml`
  - `docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/docker-compose.override.yml up -d --build`
  - Sets production flags, disables API key echo, and tightens defaults.

Both reverse proxy examples need Docker Compose with support for the `!reset`
tag. Before starting either stack, replace `up -d --build` in the command below
with `config`. Check that `app` exposes port 8000 internally without a host
mapping and that the proxy publishes ports 80 and 443. The base file alone
still publishes 8000. These overlays do not change database or Redis ports.

- Reverse proxy (Caddy): `Dockerfiles/docker-compose.proxy.yml`
  - `docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/docker-compose.proxy.yml up -d --build`
  - Caddy forwards requests to `app:8000` over the Compose network.
  - Sample: `Helper_Scripts/Samples/Caddy/Caddyfile.compose`.

- Reverse proxy (Nginx): `Dockerfiles/docker-compose.proxy-nginx.yml`
  - `docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/docker-compose.proxy-nginx.yml up -d --build`
  - Mount `Helper_Scripts/Samples/Nginx/nginx.conf` and your certs.

- Postgres (basic standalone): `Dockerfiles/docker-compose.postgres.yml`
  - Start standalone Postgres for advanced/custom stacks.
  - Public multi-user profile overrides belong in `tldw_Server_API/Config_Files/.env`:
    - `TLDW_DATABASE_URL_OVERRIDE=postgresql://tldw_user:generated-password@localhost:5432/tldw_users`
    - `TLDW_JOBS_DB_URL_OVERRIDE=postgresql://tldw_user:generated-password@localhost:5432/tldw_jobs`
  - Start the helper database with `docker compose -f Dockerfiles/docker-compose.postgres.yml up -d`.

- Postgres + pgvector + pgbouncer (dev): `Dockerfiles/docker-compose.pg.yml`
  - `docker compose -f Dockerfiles/docker-compose.pg.yml up -d`

- Dev overlay (unified streaming pilot): `Dockerfiles/docker-compose.dev.yml`
  - `docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/docker-compose.dev.yml up -d --build`
  - Sets `STREAMS_UNIFIED=1` (keep off in production until validated).

- Host-visible storage variant: `Dockerfiles/docker-compose.host-storage.yml`
  - `docker compose --env-file tldw_Server_API/Config_Files/.env -f Dockerfiles/docker-compose.host-storage.yml up -d --build`
  - Use this instead of the default base compose file when you want bind mounts under `docker-data/`.

- WebUI overlay: `Dockerfiles/docker-compose.webui.yml`
  - `docker compose -f Dockerfiles/docker-compose.single-user.yml -f Dockerfiles/docker-compose.webui.yml up -d --build`
  - Adds `webui` (Next.js standalone) on `http://localhost:8080`.
  - Single-user WebUI auth is runtime-configured. The `webui` service receives `AUTH_MODE`, `SINGLE_USER_API_KEY`, and `TLDW_WEBUI_EXPOSE_RUNTIME_AUTH`; the browser does not require `NEXT_PUBLIC_X_API_KEY` for the default local quickstart. The overlay defaults runtime-auth exposure to disabled unless `setup-docker-single` or another local setup path writes `TLDW_WEBUI_EXPOSE_RUNTIME_AUTH=1` to the compose env file.
  - Automatic session provisioning is limited to that explicitly runtime-enabled `single_user` quickstart on a direct loopback request. A non-loopback Host or peer, any noncanonical or mismatched forwarding metadata, advanced/hosted mode, or a disabled runtime-auth flag fails closed without returning the API key to browser JavaScript. The only forwarded metadata accepted is the exact self-consistent local quartet injected by Next itself (peer, Host, port, and protocol must match the direct request).
  - The browser receives an opaque `tldw_single_user_session` cookie by default. It is HttpOnly, host-only (no `Domain`), `Path=/api`, `SameSite=Lax`, and expires after 30 days. `SINGLE_USER_SESSION_COOKIE_NAME` is passed to both API and WebUI services so custom names stay in parity. The separate `csrf_token` cookie is intentionally readable so the WebUI can echo it as `X-CSRF-Token` on state-changing cookie-authenticated requests.
  - Manually configured remote single-user servers use the explicit **Remember on this device** choice instead of a password-manager prompt. Enabled stores the origin-bound API key in WebUI local storage or extension-local storage; disabled keeps it only in browser/extension session storage and clears it when that browser session closes.
  - Because this overlay publishes only loopback HTTP, its `app` override explicitly enables CSRF and sets `SESSION_COOKIE_SECURE=0`. TLS and every non-loopback or reverse-proxied deployment must use `SESSION_COOKIE_SECURE=1`; those deployments are not automatically provisioned by this release and need an explicit trusted-origin/proxy policy.
  - A hard reload or browser relaunch with the same profile reuses the persistent session until expiry. Logout revokes only the current server-side session and clears its cookie. Changing `SINGLE_USER_API_KEY` and restarting the API changes the session-token verification key, so previously issued cookies stop authenticating; restart the WebUI with the same new server-side key before provisioning replacement sessions.

- Embeddings workers + monitoring: `Dockerfiles/docker-compose.embeddings.yml`
  - Base workers only: `docker compose -f Dockerfiles/docker-compose.embeddings.yml up -d`
  - With monitoring profile (Prometheus + Grafana):
    - `docker compose -f Dockerfiles/docker-compose.embeddings.yml --profile monitoring up -d`
  - With debug profile (Redis Commander):
    - `docker compose -f Dockerfiles/docker-compose.embeddings.yml --profile debug up -d`
  - Scale workers: `docker compose -f Dockerfiles/docker-compose.embeddings.yml up -d --scale chunking-workers=3 --scale embedding-workers=2 --scale storage-workers=1 --scale content-workers=1`

## Images

- App image: `Dockerfiles/Dockerfile.prod` (built by base compose)
  - Uses a multi-stage build so compiler/dev packages stay in the builder stage.
- WebUI image: `Dockerfiles/Dockerfile.webui` (used by WebUI overlay)
- Worker image: `Dockerfiles/Dockerfile.worker` (used by embeddings compose)

## Published Images

For the full CI/CD pipeline details (workflow triggers, tagging conventions, attestation, and how to add new images), see [Docs/Development/Container_Image_Lifecycle.md](../Docs/Development/Container_Image_Lifecycle.md).

- During the pre-counsel frontend licensing freeze, WebUI and Admin UI images
  are build-checked on pull requests but are not pushed by `publish-ghcr-main`
  or `publish-docker`.
- `publish-ghcr-main` publishes only the GPL backend API image with `main` and
  `sha-<shortsha>` tags: `ghcr.io/<owner>/<repo>:main`.
- Protected image publishing resumes only through a release-specific licensing
  workflow after artifact notices and image separation pass their later gate.
- The API image is direct-run friendly.
- WebUI and Admin UI remain locally buildable and compose-first unless the
  operator supplies compatible runtime wiring.
- `BYOK_ENCRYPTION_KEY` is only auto-generated for fresh auth databases. When reusing an existing auth DB or volume with encrypted provider secrets, keep the prior key (or rotate via `BYOK_SECONDARY_ENCRYPTION_KEY`) instead of starting with a blank placeholder.

## Notes

- Run compose commands from repo root so relative paths resolve correctly.
- For production, follow `Docs/Deployment/Production_Reference_Deployment.md`;
  pairing a quickstart app with a proxy is not an equivalent security boundary.
- GPU for embeddings workers: ensure the host has NVIDIA runtime configured and adjust `CUDA_VISIBLE_DEVICES` as needed in the embeddings compose.
- To avoid publishing the app port on host when using a proxy overlay, do not also map `8000:8000` in `app`.

## Troubleshooting

- Health checks: application containers probe loopback `/internal/ready`;
  PostgreSQL and Redis include private health checks. Public `/health` is the
  minimal liveness surface.
- If the app fails waiting for DB, check Postgres readiness; for public multi-user external DB overrides, verify `TLDW_DATABASE_URL_OVERRIDE` and `TLDW_JOBS_DB_URL_OVERRIDE`.
- `single_user` quickstart bootstraps a strong `SINGLE_USER_API_KEY` (when missing/placeholder) and performs one-time AuthNZ initialization based on the marker file `/app/Databases/.authnz_initialized_single_user` stored in the attached volume.
- Initialization is skipped when that marker already exists, and will re-run only after volume replacement or marker removal (force re-init by deleting the marker, or by reinitializing the auth DB and clearing the marker).
- For the public `multi_user` profile, the first admin is bootstrapped from `ADMIN_USERNAME` / `ADMIN_PASSWORD` during `make setup-docker-multi` and first container start; manual AuthNZ/admin initialization is for advanced/custom flows only.
- View full logs: `docker compose ... logs -f`
