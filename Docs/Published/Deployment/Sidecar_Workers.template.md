# Sidecar Workers

Sidecar mode runs Jobs workers as separate processes instead of threads inside the API server.
This isolates failures, avoids blocking the main event loop, and is recommended when you run multiple Uvicorn workers.
It also reduces SQLite lock contention by avoiding per-Uvicorn-worker background threads.

Source of truth:
- `Docs/Deployment/sidecar_workers_manifest.json`
- `Helper_Scripts/Deployment/generate_sidecar_files.py`
After changes, regenerate: `python Helper_Scripts/Deployment/generate_sidecar_files.py`.

Important: set `TLDW_WORKERS_SIDECAR_MODE=true` for the API process so it skips in-process workers.

A worker that can make an LLM call (audio, media ingest, data tables, Prompt Studio, long-form TTS, reading-list import with LLM claims extraction and the evaluations A/B test worker) loads the admin LLM provider overrides from the AuthNZ database when it starts, and keeps them fresh. It needs the same `DATABASE_URL` as the API process. It refuses to start if it cannot load them, and while it cannot read them it refuses every LLM call (TASK-15581).

## Workers and entrypoints

{{WORKER_LIST}}

## Option A: start-sidecars.sh (local/dev)

```bash
bash start-sidecars.sh
```

The launcher supervises the API and every worker it starts. If any exits,
even with status zero, the launcher identifies the process and log file,
stops the other children and exits with status 1. A profile that selects
no workers runs the API alone. Use Ctrl-C or send TERM to stop normally
with status 0. Children share a five-second grace period after TERM before
the launcher sends KILL to any that remain.

With curl installed, startup waits for `/health` before launching workers.
Each probe allows one second to connect and two seconds overall. By default
the launcher tries up to 60 times with one second between failures. It stops
early if the API exits. Exhausting the attempts stops the stack with status 1.
Without curl the launcher prints a warning and skips the health wait.

Tunable env vars:
- `TLDW_SIDECAR_WORKERS={{DEFAULT_WORKERS}}`
{{OPTIONAL_NOTE}}
- `TLDW_ENV_FILE=/path/to/.env`
- `TLDW_LOG_DIR=/path/to/logs`
- `TLDW_WAIT_FOR_SERVER_HEALTH=true`
- `TLDW_SERVER_HEALTH_URL=http://127.0.0.1:8000/health`
- `TLDW_SERVER_HEALTH_RETRIES=60`
- `TLDW_SERVER_HEALTH_INTERVAL=1`
- `TLDW_WORKERS_MANIFEST=/path/to/sidecar_workers_manifest.json`
- `UVICORN_HOST/UVICORN_PORT/UVICORN_WORKERS/UVICORN_RELOAD/UVICORN_EXTRA_ARGS`

## Option B: Docker Compose overlay

```bash
# Base compose + sidecar workers
docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/docker-compose.workers.yml up -d --build
```

For PostgreSQL, use the same command with `DATABASE_URL` and `JOBS_DB_URL` set to the appropriate PostgreSQL DSNs.
The base file supplies the `app`, `postgres` and `redis` services and shared volumes.

### Audio transcription

By default, `worker-audio` takes every audio pipeline stage from `default`, including
`audio_transcribe`. No GPU worker or queue override is required. To check a job,
look for one completed `audio_transcribe` followed by `audio_store` on `default`.
The final Jobs result holds the transcript in `result.payload.text`. When submitting
`local_path`, choose a permitted directory mounted at the same path in the API
and worker containers. Their default `/tmp` directories are separate.

To dedicate one NVIDIA GPU to transcription, first configure a compatible container
runtime, speech backend and model. The overlay reserves a device. The selected
backend controls whether inference uses it. Set `AUDIO_JOBS_SHARED_DIR` to the
absolute path of a private directory on the Docker host, writable by the image's
UID 10001. Create it before startup and allow space for downloads and converted WAVs.

```bash
export AUDIO_JOBS_SHARED_DIR=/srv/tldw/audio-jobs
docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/docker-compose.workers.yml \
  -f Dockerfiles/docker-compose.workers.audio-gpu.yml up -d --build
```

The extra file sets `AUDIO_JOBS_GPU_TRANSCRIBE=true` on `worker-audio` and starts
`worker-audio-transcribe` against the same Jobs database. Only `audio_transcribe`
moves to `transcribe`. The dedicated worker sends subsequent stages back to
`default`. The API and both workers see the same directory at `/tmp/audio-jobs`.
URL jobs use it automatically. For local files, use a permitted absolute
`local_path` visible at the same location in all three containers.

Drain active jobs before switching modes or cleaning up scratch files. If the
dedicated worker stops, restore it to process pending `transcribe` jobs. To return
to CPU mode after draining, stop and remove `worker-audio-transcribe` with the
three-file configuration, then run the base and workers command without the GPU file. For standalone deployments, see the
[Audio Jobs API](../API-related/Audio_Jobs_API.md#gpu-worker-stub).

## Option C: systemd (Linux)

Example units and timers are in `Docs/Deployment/systemd/`.
Copy the ones you need into `/etc/systemd/system/` and update:
- `WorkingDirectory` to your repo root
- `ExecStart` to your venv python
- `User`/`Group` and `EnvironmentFile`

```bash
sudo cp Docs/Deployment/systemd/tldw-worker-chatbooks.service /etc/systemd/system/
sudo cp Docs/Deployment/systemd/tldw-worker-chatbooks.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now tldw-worker-chatbooks.service
```

Timers are optional. They trigger a one-time start shortly after boot or when the
timer is enabled, which can be useful if you prefer enabling timers instead of
services directly. Most installs should enable the `.service` units and skip the
`.timer` units.

## Option D: launchd (macOS)

Example plists are in `Docs/Deployment/launchd/`.
Copy to `~/Library/LaunchAgents` (per-user) or `/Library/LaunchDaemons` (system-wide),
update the paths, and adjust `UserName`/`GroupName` as needed (LaunchDaemons should use
a dedicated service account; LaunchAgents should remove those keys or set them to your login user),
then load them.

```bash
mkdir -p ~/Library/LaunchAgents
cp Docs/Deployment/launchd/com.tldw.worker.chatbooks.plist ~/Library/LaunchAgents/

# Ensure launchd log directory exists and is writable by the service user.
# For LaunchAgents, set SERVICE_USER/GROUP to your login user.
SERVICE_USER="${SERVICE_USER:-tldw}"
SERVICE_GROUP="${SERVICE_GROUP:-tldw}"
sudo mkdir -p /opt/tldw_server/logs/launchd
sudo chown "$SERVICE_USER":"$SERVICE_GROUP" /opt/tldw_server/logs/launchd
sudo chmod 0755 /opt/tldw_server/logs/launchd

# Modern macOS (10.11+)
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.tldw.worker.chatbooks.plist

# Legacy (deprecated)
launchctl load -w ~/Library/LaunchAgents/com.tldw.worker.chatbooks.plist
```

Confirm the log directory is writable (default `/opt/tldw_server/logs/launchd`).
Launchd writes `StandardOutPath` and `StandardErrorPath` to this directory, so missing
or non-writable paths will prevent the job from starting.
Use `launchctl list | grep tldw.worker` to confirm the worker is running.
