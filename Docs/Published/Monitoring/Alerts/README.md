# Grafana Alerting

This folder contains sample Grafana managed alert rules (YAML) and guidance. Mount this directory into Grafana at `/etc/grafana/provisioning/alerting` to auto-load rules on startup.

How to enable
- In Docker Compose, add a volume: `./Docs/Deployment/Monitoring/Alerts:/etc/grafana/provisioning/alerting`
- Ensure your Prometheus datasource UID is `prometheus` (rules reference it).

Included files
- `app-alerts.yml` - App/API alerts (HTTP 5xx ratio, high p95 latency, LLM cost rate)
- `mcp-alerts.yml` - MCP Unified alerts (p95 latency, rate limit spikes, connection errors)
- `rag-alerts.yml` - RAG alerts (LLM reranker timeouts, exceptions, budget exhaustions; cache hit ratio)
- `rag-slo-alerts.yml` - RAG SLOs (p95 latency, faithfulness ratio, burn-rate)

Notes
- The YAML uses Grafana’s unified alerting provisioning (apiVersion: 1).
- Adjust thresholds, folders, and intervals to match your environment.
- If you don’t see rules, check Grafana logs for provisioning errors.
- Grafana starts with a rule it cannot evaluate and then raises an error or a false alarm for it. In an expression, write another step as `$A` in `math` and as `A` in `threshold`, give each `threshold` one entry under `conditions` with an `evaluator`, and use instant queries. End with a `threshold`: Grafana treats NaN, which an idle histogram or a 0/0 ratio gives, as firing.
- The rules set `noDataState: OK`, because the app exports a counter only after its first event. They therefore stay quiet when Prometheus cannot scrape the app; alert on `up == 0` for that. When Grafana cannot query Prometheus at all, `execErrState: Error` raises a `DatasourceError` alert; without it every rule would fire under its own name.
- The MCP metrics are only on `/api/v1/mcp/metrics/prometheus`. The shipped Prometheus configurations scrape it as a second job, but besides the login the API needs `MCP_ALLOWED_IPS` with the address of Prometheus in its environment, or it answers 403; see `../Metrics_Cheatsheet.md`.
- With several API workers (`UVICORN_WORKERS`, 4 in `docker-compose.yml`) a scrape returns the counters and histograms of all of them added up, so the rules work with any number of workers. The other workers' counts can be 5 seconds old. Gauges, for example memory use, are those of the one worker that answered.
- This needs the launcher of the Docker image, `python -m tldw_Server_API.scripts.run_server_guarded_mcp --workers N`. If you start several workers another way (`uvicorn --workers`, Gunicorn), put `TLDW_METRICS_WORKER_DIR=$(mktemp -d)` before the command, which gives them a new private directory to share. Do not use it with a launcher that replaces workers all the time (Gunicorn `--max-requests`), because the counts of every ended worker stay there until the server stops. Without the variable each scrape shows one worker only, the rates are wrong and rules can fire without a cause, most easily the LLM cost rule.

Recommended PromQL (examples)
- HTTP 5xx ratio (5m): `sum(rate(http_requests_total{status=~"5.."}[5m])) / sum(rate(http_requests_total[5m]))`
- HTTP p95 per endpoint: `histogram_quantile(0.95, sum by (le,endpoint) (rate(http_request_duration_seconds_bucket[5m])))`
- MCP p95 per method: `histogram_quantile(0.95, sum(rate(mcp_request_duration_seconds_bucket[5m])) by (le, method))`
- MCP invalid params (schema/validator failures): `sum(rate(mcp_tool_invalid_params_total[5m])) by (module, tool)`
- MCP validator missing (write tools): `sum(rate(mcp_tool_validator_missing_total[5m])) by (module, tool)`
- RAG cache hit rate: `sum(rate(rag_cache_hits_total[5m])) / (sum(rate(rag_cache_hits_total[5m])) + sum(rate(rag_cache_misses_total[5m])))`
- RAG reranker timeouts: `sum(rate(rag_reranker_llm_timeouts_total[5m]))`
- RAG reranker budget exhaustions: `sum(rate(rag_reranker_llm_budget_exhausted_total[5m]))`
- RAG reranker exceptions: `sum(rate(rag_reranker_llm_exceptions_total[5m]))`

## Redis Failover Alerts

- Unexpected Redis fallback (any): `sum(rate(infra_redis_fallback_total[5m])) > 0`
  - Fire on any non-zero rate to catch silent failover to in-memory stub.
  - Investigate connectivity, DNS, ACLs, or cluster health. In `RG_BACKEND=redis` with `RG_REDIS_FAIL_MODE=fail_closed`, the app now fails fast at boot if Redis is unreachable.

## AuthNZ Security Alerts

The AuthNZ scheduler now emits structured security alerts (auth failure spikes, rate-limit storms). To deliver them:

1. Provide settings via environment or `.env` (preferred):
   ```
   SECURITY_ALERTS_ENABLED=true
   SECURITY_ALERT_MIN_SEVERITY=high
   SECURITY_ALERT_WEBHOOK_URL=https://hooks.slack.com/services/XXX/YYY/ZZZ
   # Optional headers as JSON (e.g., for custom auth):
   SECURITY_ALERT_WEBHOOK_HEADERS={"Authorization":"Bearer ${SLACK_TOKEN}"}
   ```
2. For email delivery, also set:
   ```
   SECURITY_ALERT_EMAIL_TO=secops@example.com
   SECURITY_ALERT_EMAIL_FROM=authnz-alerts@example.com
   SECURITY_ALERT_SMTP_HOST=smtp.example.com
   SECURITY_ALERT_SMTP_PORT=587
   SECURITY_ALERT_SMTP_STARTTLS=true
   SECURITY_ALERT_SMTP_USERNAME=smtp-user
   SECURITY_ALERT_SMTP_PASSWORD=${SMTP_PASSWORD}
   ```
3. (Optional) Override the JSONL sink path (defaults to `Databases/security_alerts.log`):
   ```
   SECURITY_ALERT_FILE_PATH=/var/log/tldw/security_alerts.log
   ```

4. (Optional) Tune per-sink severity floors so noisier channels stay quiet:
   ```
   SECURITY_ALERT_WEBHOOK_MIN_SEVERITY=medium
   SECURITY_ALERT_EMAIL_MIN_SEVERITY=critical
   SECURITY_ALERT_FILE_MIN_SEVERITY=low
   ```

5. (Optional) Extend the retry backoff after delivery failures (seconds):
   ```
   SECURITY_ALERT_BACKOFF_SECONDS=45
   ```

 All values can also be supplied via `[AuthNZ]` in `Config_Files/config.txt` (see `Env_Vars.md` for keys). The dispatcher writes to the file sink even when webhooks or SMTP fail, so operators can tail the log during setup.

## Runbook: RAG Reranker Alerts

When RAG reranker alerts fire, use this quick triage:

- Timeout spikes (rag_reranker_llm_timeouts_total)
  - Check provider status/latency (OpenAI/Anthropic/etc.).
  - Verify network egress and DNS. Inspect app logs around reranking calls.
  - Consider lowering `top_k` or switching to `flashrank`/`cross_encoder` temporarily.
  - Tune guardrails if appropriate: `RAG_LLM_RERANK_TIMEOUT_SEC`, `RAG_LLM_RERANK_TOTAL_BUDGET_SEC`.

- Budget exhausted (rag_reranker_llm_budget_exhausted_total)
  - Indicates many docs or slow LLM scoring. Confirm `RAG_LLM_RERANK_MAX_DOCS` and `top_k` are reasonable.
  - Prefer hybrid or FlashRank to reduce LLM reliance. Validate vector store responsiveness.

- Exceptions (rag_reranker_llm_exceptions_total)
  - Inspect server logs for stack traces in reranker; check provider API errors and quotas.
  - Validate credentials and model IDs in config/env.

- Docs scored near zero
  - These two rules see the reranker only after it has scored a document since the app started. They stay quiet if it never worked or is not in use.
  - Confirm there is active RAG traffic. If traffic exists, check that reranking is enabled and strategy isn’t `none`.
  - Ensure guardrails aren’t overly strict (e.g., `RAG_LLM_RERANK_MAX_DOCS=0`).
  - If using a custom LLM reranker provider, validate model availability.

Dashboards
- Use `Helper_Scripts/Samples/Grafana/README.md` for provisioning and dashboard import patterns; add reranker-focused panels using the metrics listed above.
## MCP Validation Alerts (examples)

These sample rules help catch noisy clients or missing validator implementations in write tools.

Save as its own `.yml` file next to `mcp-alerts.yml`:
```yaml
apiVersion: 1
groups:
  - orgId: 1
    name: mcp-validation
    folder: MCP Unified
    interval: 1m
    rules:
      - uid: mcp_invalid_params_rate
        title: MCP - Invalid Params (Schema/Validator)
        condition: B
        data:
          - refId: A
            datasourceUid: prometheus
            relativeTimeRange:
              from: 300
              to: 0
            model:
              expr: sum(rate(mcp_tool_invalid_params_total[5m])) by (module, tool)
              instant: true
          - refId: B
            datasourceUid: __expr__
            model:
              type: threshold
              expression: A
              conditions:
                - evaluator:
                    type: gt
                    params:
                      - 0.2
        for: 5m
        noDataState: OK
        execErrState: Error
        labels:
          severity: warning
          service: mcp
          category: validation

      - uid: mcp_validator_missing
        title: MCP - Missing Validator Override (Write Tools)
        condition: B
        data:
          - refId: A
            datasourceUid: prometheus
            relativeTimeRange:
              from: 300
              to: 0
            model:
              expr: sum(rate(mcp_tool_validator_missing_total[5m])) by (module, tool)
              instant: true
          - refId: B
            datasourceUid: __expr__
            model:
              type: threshold
              expression: A
              conditions:
                - evaluator:
                    type: gt
                    params:
                      - 0
        for: 10m
        noDataState: OK
        execErrState: Error
        labels:
          severity: critical
          service: mcp
          category: validation
```

Operational guidance
- A sustained non-zero `mcp_tool_invalid_params_total` rate usually indicates:
  - Clients sending wrong argument shapes (fix SDKs/clients),
  - Mismatched inputSchema vs. server expectations (update schema), or
  - Legitimate rejections by module validators (tighten docs/tooling).
- Any non-zero `mcp_tool_validator_missing_total` suggests a write-capable tool was registered without a strict validator-treat as a release-blocking quality issue.
