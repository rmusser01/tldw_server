# Phase 11 watchlist notification delivery

TASK-17970 covers the one remaining entry in the [Phase 10 register](phase10_table_review.csv). The [Phase 11 register](phase11_table_review.csv) records the code changes and deployment checks separately. No further repository entries remain in this inventory. This is a review of Watchlist content alerts and their shared delivery path.

## What changed

| Boundary | Verified behavior |
| --- | --- |
| [Match and record](../../tldw_Server_API/app/core/Watchlists/content_alerts.py) | Matching reloads the item from the current account's database. The target must be the job's watchlist or a current membership of the source. Manual refresh can still fan out to multiple memberships. |
| [Alert storage](../../tldw_Server_API/app/core/DB_Management/Watchlists_DB.py) | The item, job, run and source must agree. The owner retains the title, snippet, matched text, rule and evidence in the Watchlist inbox. |
| [Monitoring delivery](../../tldw_Server_API/app/core/Monitoring/notification_service.py) | Immediate and batched Watchlist payloads contain IDs, severity, rule kind, routing tags and timing metadata. The monitoring file and webhook no longer receive rule patterns, titles, snippets or matched text from these alerts. Generic Watchlist notifications do not use SMTP. |
| [Recent events](../../tldw_Server_API/app/api/v1/endpoints/monitoring.py) | The API filters older Watchlist records, including nested digest entries. It skips malformed lines. The original files, earlier webhook deliveries and forwarded copies are unchanged. |
| Local files | Newly created POSIX files request mode 0600. The reader and writer reject paths replaced with symbolic links and reject nonregular files except the system discard device. Existing permissions are unchanged. |
| Delayed delivery | Changes to the enabled state, file or webhook invalidate queued webhook work in that process. Stored digests go only to the file and webhook they were queued for. Each webhook retry rechecks the settings generation. In-flight requests can still finish at their original destination. HTTP requests opt into sensitive observability. |

## Production checklist

1. **Check every publisher.** Inspect the effective environment and `monitoring.notifications` configuration for each API and background worker process. Check `MONITORING_NOTIFY_ENABLED`, `MONITORING_NOTIFY_MIN_SEVERITY`, `MONITORING_NOTIFY_DIGEST_MODE`, `MONITORING_NOTIFY_FILE` and `MONITORING_NOTIFY_WEBHOOK_URL`. The defaults are disabled, critical severity and immediate delivery. The admin settings API masks the URL and changes only the running process. Persist approved changes in deployment configuration, then roll them out to every publisher.
2. **Verify readers and recipients.** Check who has `system.logs` or equivalent administrative access. These readers see cross-account metadata. Settings changes and synthetic tests also require `system.configure` and write scope for API keys. Check the webhook's receiving channel, integrations and forwarding rules. Disable the webhook if this audience is inappropriate. If the URL could have been exposed before Phase 10, rotate it at the provider and replace it in the deployment secret store. Do not paste the URL into logs or tickets.
3. **Inspect retained copies.** Locate the configured JSONL file, normally `Databases/monitoring_notifications.log`. Check owner, mode, parent directory, volume permissions and log rotation under the actual service account. Verify the log collector, backups and downstream archive readers. Restrict old copies containing text according to retention policy. Changing the API response does not remove those copies.
4. **Check timing before switching destinations.** Hourly and daily settings store pending items per recipient in the monitoring database, and the application's lifecycle worker sends them when they are due. Each item stays bound to the file and webhook it was queued for, also after a restart. Drain approved pending work before a planned change, because a different destination never receives it. Disable first if the old destination is untrusted, and change the destination before enabling again. Disabling alone keeps waiting digests for the same destination.
5. **Verify with synthetic data.** Use two test accounts and different harmless marker phrases, one per watchlist. Trigger a matching item at the configured threshold in each account. Check the owner inbox for full evidence and verify the other account cannot read it. Inspect the actual JSONL and webhook payloads for metadata only and separate digest recipients. Verify reception at the destination. A local logged or batched outcome does not confirm remote delivery. The generic admin test sends a different notification type.

## Verification

140 distinct targeted tests passed. The 76 monitoring and Guardian cases cover permissions, historical reads, file handling, queue and retry behavior, recipient separation and configuration changes. The 49 Watchlist pipeline and database cases include colliding local IDs and mismatched foreign references. One additional PostgreSQL test exercises two accounts sharing a backend. Four full application API tests passed separately with a longer startup timeout after initial OpenAPI generation timed out. Ten review register checks passed.

Compilation and whitespace checks passed. Bandit reported no non-assert findings. Ruff reported 21 existing findings and no additions against `369d015eab7`. The repository-wide suite was outside this targeted run.

## Limits and architecture

Tests use temporary databases and files, mocked HTTP delivery and synthetic evidence. No production services, accounts, provider credentials or stored logs were changed. The file guard assumes operators protect the directory tree. The monitoring destination remains a shared operator channel. These controls do not turn it into a private per-user delivery service.

ADR required: no. This change applies existing ownership and monitoring permissions. [ADR-362](../ADR/362-watchlists-creation-boundaries.md) is related proposed guidance on Watchlist ownership.
