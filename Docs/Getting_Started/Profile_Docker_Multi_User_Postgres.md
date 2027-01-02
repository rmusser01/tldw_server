# Docker Multi-User + Postgres Setup

Use this profile for team-style deployments with JWT auth mode, a first admin account, and bundled PostgreSQL. This is the shared server/operator path: the solo wizard is not the multi-user path. If you select multi-user from first-time setup, follow the multi-user setup guide and operator checklist before exposing the server to users.

> **Windows:** Use WSL2 for the documented make commands. If you prefer PowerShell, run the equivalent tldw-setup command shown under each step and start Docker Desktop before Docker profiles.

## Prepare

Prerequisites:

- Docker Engine or Docker Desktop
- Docker Compose
- Git
- Python 3.12+ for the lightweight `tldw-setup` helper used by the Makefile

Choose a unique admin password with at least 10 characters, uppercase and lowercase letters, a number, and a symbol. Avoid your username and three-character repeats or sequences. The prompt below hides your input.

```bash
git clone https://github.com/rmusser01/tldw_server.git
cd tldw_server
export ADMIN_USERNAME=tldw-admin
printf 'Admin password: '
IFS= read -rs ADMIN_PASSWORD
printf '\n'
export ADMIN_PASSWORD
make setup-docker-multi
```

PowerShell / no-`make` equivalent:

```powershell
$env:ADMIN_USERNAME="tldw-admin"
$setupAdminPassword = Read-Host "Admin password" -AsSecureString
$env:ADMIN_PASSWORD = [System.Net.NetworkCredential]::new("", $setupAdminPassword).Password
py -3.12 -m venv .setup-venv
.\.setup-venv\Scripts\python -m pip install --upgrade pip setuptools wheel
.\.setup-venv\Scripts\python -m pip install "typer>=0.12.0" "loguru>=0.7.0" "httpx>=0.24.0" "python-dotenv>=1.0.0" "cryptography>=41.0.0"
.\.setup-venv\Scripts\python -m tldw_Server_API.cli.wizard.cli init --profile docker-multi-postgres --env-file tldw_Server_API/Config_Files/.env --default --yes
```

`make setup-docker-multi` creates or updates `tldw_Server_API/Config_Files/.env` for `AUTH_MODE=multi_user`, bundled Postgres, required JWT/MCP/BYOK secrets, and the first admin bootstrap values. Keep that `.env` file with your backups.

## Start

```bash
make start-docker-multi
```

PowerShell / no-`make` equivalent:

```powershell
$env:TLDW_ENV_FILE=(Resolve-Path "tldw_Server_API/Config_Files/.env").Path
docker compose -f Dockerfiles/docker-compose.multi-user-postgres.yml up -d --wait
```

The API starts at http://127.0.0.1:8000. This profile uses the bundled Postgres and Redis services from `Dockerfiles/docker-compose.multi-user-postgres.yml`.

Default persistence uses Docker named volumes:

- `app-data` backs `/app/Databases`, including per-user databases, uploads, first-run markers, and vector stores.
- `postgres_data` backs the bundled Postgres database.
- `redis_data` backs the bundled Redis container.
- `models-data` backs `/app/models`, where local embedding models, FlashRank and Whisper are downloaded.
- No nested named volume is mounted under /app/Databases/user_databases.

`docker compose down` keeps named volumes. `docker compose down -v` deletes the named volumes and removes persisted data.

## Verify

```bash
make verify-docker-multi
```

PowerShell / no-`make` equivalent:

```powershell
.\.setup-venv\Scripts\python -m tldw_Server_API.cli.wizard.cli verify --profile docker-multi-postgres --env-file tldw_Server_API/Config_Files/.env --base-url http://127.0.0.1:8000 --first-value
```

Manual spot checks:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/docs > /dev/null && echo "docs-ok"
curl -sS http://127.0.0.1:8000/api/v1/config/quickstart
```

## First Value

Run the provider-independent first-value ingest/search check. `make verify-docker-multi` logs in with the generated admin credentials, posts a small Markdown document to `/api/v1/media/add`, then searches for a fresh marker through `/api/v1/media/search`. Verification waits up to five seconds for the new document to appear and checks its content.

```bash
make verify-docker-multi
```

If the first-value check fails, confirm `ADMIN_USERNAME` and `ADMIN_PASSWORD` are still exported in the shell running verification.

## Audio Path

Stock Docker CPU/default audio works with the bundled container dependencies. If you edit host-side audio config or add host-side model files, rebuild the image or use the documented host-storage/custom image path so those changes are visible inside the container.

After this profile is running, continue with one of:

- [First-Time Audio Setup: CPU Systems](./First_Time_Audio_Setup_CPU.md)
- [First-Time Audio Setup: GPU/Accelerated Systems](./First_Time_Audio_Setup_GPU_Accelerated.md)

## Troubleshoot

- If Docker is not reachable on Windows, start Docker Desktop and run the documented commands from WSL2.
- If setup fails, confirm both `ADMIN_USERNAME` and `ADMIN_PASSWORD` are set in the shell that runs setup.
- If startup fails, check the bundled `postgres` service logs and only inspect `TLDW_DATABASE_URL_OVERRIDE` / `TLDW_JOBS_DB_URL_OVERRIDE` if you intentionally configured external databases.
- If login fails, check app logs with `docker compose -f Dockerfiles/docker-compose.multi-user-postgres.yml logs --tail=200 app`.
- If port `8000` is already in use, stop the conflicting process or change the host port mapping in the compose file.
- If provider validation or first chat cannot reach your inference server, remember the API server makes that outbound request, not the browser. Egress allows ports `80`, `443`, and `8080` by default; inference servers on ports such as `9099` or private/LAN/loopback addresses need `WORKFLOWS_EGRESS_ALLOWED_PORTS` and possibly `WORKFLOWS_EGRESS_BLOCK_PRIVATE=false`, then a restart. In Docker, use an address reachable from the app container.
- If you need a full reset, stop the stack and remove volumes with `docker compose -f Dockerfiles/docker-compose.multi-user-postgres.yml down -v`.

## Optional Add-ons

- Add the WebUI overlay after the API profile is healthy:
  ```bash
  TLDW_ENV_FILE=$(pwd)/tldw_Server_API/Config_Files/.env \
    docker compose -f Dockerfiles/docker-compose.multi-user-postgres.yml \
    -f Dockerfiles/docker-compose.webui.yml up -d --wait
  ```
- Advanced external Postgres: keep the public bundled Postgres default unless you already operate Postgres. To use external auth/jobs databases, set these in `tldw_Server_API/Config_Files/.env` before `make start-docker-multi`:
  ```bash
  TLDW_DATABASE_URL_OVERRIDE=postgresql://your_user:your_pass@your-host:5432/tldw_users
  TLDW_JOBS_DB_URL_OVERRIDE=postgresql://your_user:your_pass@your-host:5432/tldw_jobs
  ```
- Follow `Docs/User_Guides/Server/Multi-User_Postgres_Setup.md` for production hardening, account policy, and operational details.
- Treat `Docs/User_Guides/Server/Multi-User_Postgres_Setup.md` as the multi-user setup guide and `Docs/Deployment/Long_Term_Admin_Guide.md` as the operator checklist for ongoing operation.
