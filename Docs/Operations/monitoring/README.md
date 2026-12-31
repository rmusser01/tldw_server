# Monitoring (Prometheus + Alertmanager)

This directory contains Prometheus alert rules and an Alertmanager configuration for tldw_server.

## Files

- `prometheus_alerts_tldw.yml` — Prometheus rules for HTTP 5xx error spikes
- `alertmanager_email_webhook.yml` — Alertmanager routes for email + webhook delivery

## Usage (docker-compose.monitoring.yml)

The monitoring compose file adds Prometheus, Alertmanager and Grafana to the API stack of `Dockerfiles/docker-compose.yml` and mounts these configs. Set what it requires, in your shell or in the env file you pass to Compose:

```bash
export PROMETHEUS_IMAGE=prom/prometheus:v2.55.1
export PROMETHEUS_UID=65534 PROMETHEUS_GID=65534   # the user of that image
export GRAFANA_IMAGE=grafana/grafana:11.5.2
export GRAFANA_ADMIN_USER=admin GRAFANA_ADMIN_PASSWORD='choose-one'
export TLDW_METRICS_CREDENTIAL_INIT_IMAGE=tldw-server:prod   # any image with Python
# absolute path of a file with mode 0600 that holds an API key with system.logs
# (in single-user mode, your SINGLE_USER_API_KEY)
export TLDW_METRICS_API_KEY_FILE="$HOME/.tldw-metrics-api-key"
```

Then start it from the repository root:

```bash
docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/Monitoring/docker-compose.monitoring.yml up -d
```

- This starts the API stack too, or updates it when it is already running. If you start that stack with `--env-file` or more `-f` files, add the same ones here, with `docker-compose.yml` first. Otherwise Compose recreates the API without those settings.
- To add monitoring without touching a running stack, or to use it with one of the other API files in `Dockerfiles/` (except the production one), run `make monitoring-up`. It joins the stack's network and `make monitoring-down` removes only the monitoring containers. Do not combine it with the `monitoring` profile of `docker-compose.embeddings.yml`, whose Prometheus and Grafana it would replace, or with a network that has its own subnet, which the fixed address for the MCP metrics needs: use the command above for that, with your address file last.
- Do not run the monitoring file alone or put it first. Compose resolves its relative paths from the folder of the first file, which has to be `Dockerfiles/`.
- After you change the key in that file, restart the `metrics-credential-init` service, which hands it to Prometheus and keeps running.

Prometheus scrapes tldw_server over the Compose network at:

- `http://app:8000/api/v1/metrics/text`
- `http://app:8000/api/v1/mcp/metrics/prometheus`, which answers 403 until `MCP_ALLOWED_IPS` includes the address of Prometheus (see "MCP Unified" in `Docs/Deployment/Monitoring/Metrics_Cheatsheet.md`)

Alert rules are loaded from:

- `/etc/prometheus/alerts/tldw_alerts.yml`

Alertmanager listens on:

- `http://localhost:9093`

## Configure email/webhook alerts

Edit `Docs/Operations/monitoring/alertmanager_email_webhook.yml`:

- `email_configs`: set `to`, `from`, `smarthost`, `auth_username`, `auth_password_file`
- `webhook_configs`: set `url` to your alert endpoint

Example (replace values):

```yaml
receivers:
  - name: tldw-alerts
    email_configs:
      - to: "alerts@yourdomain.com"
        from: "alertmanager@yourdomain.com"
        smarthost: "smtp.yourdomain.com:587"
        auth_username: "alertmanager@yourdomain.com"
        auth_password_file: "/etc/alertmanager/secrets/smtp_password"
        require_tls: true
        send_resolved: true
    webhook_configs:
      - url: "https://your-alert-endpoint.example.com/alertmanager"
        send_resolved: true
```

Provide the SMTP password via the mounted secret file used by the monitoring compose:

```bash
mkdir -p Dockerfiles/Monitoring/secrets
printf '%s' 'your-smtp-password' > Dockerfiles/Monitoring/secrets/smtp_password
```

## Email Sync Metrics and Alerts

Gmail connector sync now emits these Prometheus metrics:

- `email_sync_runs_total{provider,status}`: counter for `success|failed|skipped`.
- `email_sync_failures_total{provider,reason}`: failure counter by reason.
- `email_sync_recovery_events_total{provider,outcome}`: cursor recovery outcomes (`bounded_replay|full_backfill_required`).
- `email_sync_lag_seconds{provider}`: histogram of observed sync lag on successful runs.

Suggested dashboard queries:

```promql
sum(rate(email_sync_runs_total{provider="gmail",status="success"}[15m]))
```

```promql
sum(rate(email_sync_runs_total{provider="gmail",status="failed"}[15m]))
/
clamp_min(sum(rate(email_sync_runs_total{provider="gmail"}[15m])), 0.001)
```

```promql
histogram_quantile(
  0.95,
  sum by (le) (rate(email_sync_lag_seconds_bucket{provider="gmail"}[30m]))
)
```

Alert hooks for failure-rate and lag are defined in `prometheus_alerts_tldw.yml`.

## Notes

- To scrape an API that runs outside Docker, change `app:8000` in `Dockerfiles/Monitoring/prometheus.yml` to an address the Prometheus container can reach, such as `host.docker.internal:8000` with Docker Desktop.
- You can add more rules to `prometheus_alerts_tldw.yml` as needed.
