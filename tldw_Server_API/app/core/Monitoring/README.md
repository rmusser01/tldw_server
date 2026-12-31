# Monitoring

## 1. Descriptive of Current Feature Set

- Purpose: Topic Monitoring and lightweight notifications for watchlist‑based text scanning, plus operational APIs to manage watchlists and view alerts. (Metrics/tracing are covered in the Metrics module.)
- Capabilities:
  - Topic Monitoring Service: scans text against configured watchlists; creates alerts; de‑duplicates within a time window; supports `global`/`user`/`team`/`org` scopes.
  - Notification Service (Phase 1): local‑first JSONL sink; optional webhook/email stubs with retries; severity threshold.
  - Operational monitoring endpoints to CRUD watchlists, list/mark alerts, and inspect/update notification settings.
- Inputs/Outputs:
  - Input: free‑text strings from various sources (chat input/output, ingestion summaries, notes, RAG results).
  - Output: persisted `topic_alerts` rows and JSONL notification records; optional webhook/email sends.
- Related Endpoints (mounted under `/api/v1`):
  - List watchlists: tldw_Server_API/app/api/v1/endpoints/monitoring.py:37
  - Upsert watchlist: tldw_Server_API/app/api/v1/endpoints/monitoring.py:43
  - Delete watchlist: tldw_Server_API/app/api/v1/endpoints/monitoring.py:54
  - Reload watchlists: tldw_Server_API/app/api/v1/endpoints/monitoring.py:63
  - List alerts: tldw_Server_API/app/api/v1/endpoints/monitoring.py:70
  - Mark alert read: tldw_Server_API/app/api/v1/endpoints/monitoring.py:95
  - Get notification settings: tldw_Server_API/app/api/v1/endpoints/monitoring.py:104
  - Update notification settings: tldw_Server_API/app/api/v1/endpoints/monitoring.py:110
  - Send test notification: tldw_Server_API/app/api/v1/endpoints/monitoring.py:118
  - Tail recent notifications: tldw_Server_API/app/api/v1/endpoints/monitoring.py:141
- Related Schemas/DB
  - Schemas: tldw_Server_API/app/api/v1/schemas/monitoring_schemas.py:1 (`Watchlist` and `WatchlistRule` are defined in tldw_Server_API/app/core/Monitoring/monitoring_schemas.py:1 and re-exported)
  - DB layer: tldw_Server_API/app/core/DB_Management/TopicMonitoring_DB.py:1

## 2. Technical Details of Features

- Architecture & Data Flow
  - TopicMonitoringService: loads watchlists JSON, compiles rules, evaluates text, deduplicates, persists alerts, and calls `NotificationService`. Singleton accessor: tldw_Server_API/app/core/Monitoring/topic_monitoring_service.py:305
  - Compiled rules hold `regex`, `category`, `severity`; dangerous regex patterns are rejected; snippets are bounded to avoid large payloads.
  - Alerts persistence via `TopicMonitoringDB` (SQLite, WAL, indexes on timestamps/users/watchlists); shape defined in module docstring: tldw_Server_API/app/core/DB_Management/TopicMonitoring_DB.py:1
  - NotificationService: JSONL file sink for topic alerts with optional best-effort webhook/email attempts: tldw_Server_API/app/core/Monitoring/notification_service.py:1
  - NotificationService also serves **guardian alert dispatch** — `dispatch_guardian_notification()` in `supervised_policy.py` calls `notify_or_batch()` to route guardian alerts through the same JSONL/webhook pipeline.
  - Watchlist content alerts retain their evidence in the account inbox. Shared monitoring receives identifiers, severity, rule kind and route tags. Historical Watchlist events are filtered when the recent-events API reads the file. Raw logs and earlier deliveries can still contain private text.
  - Webhook and email share a bounded FIFO queue per process. Each channel takes one slot. The alert database insert and JSONL append run before remote dispatch. The return value reports local processing, even if the queue drops a send.
  - A full queue drops the newest channel attempt without waiting. The service counts these in `dropped_deliveries` and logs the first drop and every hundredth drop. Accepted sends retain three attempts with exponential backoff.
  - After application workers stop, shutdown closes remote admission and drains for up to five seconds, then cancels pending sends. Running calls can finish under their transport timeouts. A new lifespan resumes remote delivery lazily after the previous workers exit. The in-memory queue does not survive a process exit.
  - Generic notifications only use the JSONL sink plus optional webhook dispatch; they do not send email in the current implementation.
  - `notify()` topic-alert notifications remain immediate. Digest mode applies to generic/guardian payloads passed through `notify_or_batch()`.
  - `notify_or_batch()` buffers generic/guardian payloads by recipient in `hourly`/`daily` digest modes.
  - `flush_digest()` emits one compiled `monitoring_digest` payload per recipient through the generic notification path.
  - `flush_digest()` returns the number of buffered items successfully processed. Failed digest deliveries are requeued for a later flush instead of being dropped. A digest counts as processed once the file or the webhook queue has accepted it, so it is lost if the file write and every webhook attempt fail.
  - The API lifecycle worker checks for overdue items at startup and every UTC minute. Hourly digests become due on the next UTC hour and daily digests at midnight UTC. A manual flush includes the current interval.
  - The monitoring database (`MONITORING_ALERTS_DB`) stores sanitized items across restarts. Workers claim one recipient at a time. Claims expire after five minutes, so interruption after a sink write but before acknowledgement can cause a duplicate. Failed deliveries retry on the next tick, subject to the per-recipient cap.

- Configuration (env or config file `monitoring.*`)
  - Topic monitor:
    - `MONITORING_WATCHLISTS_FILE`: path to watchlists JSON (default `tldw_Server_API/Config_Files/monitoring_watchlists.json`).
    - `MONITORING_ALERTS_DB` selects the SQLite file shared by the alert writer, monitoring API and admin actions. The default is `Databases/monitoring_alerts.db`. Use an absolute path or a path with a directory relative to the project root. Bare filenames are invalid. If the project root cannot be resolved, set an absolute path.
    - A watchlist header and its rules commit together. Reload applies all validated definitions and requested removals in one transaction. A failed reload keeps the active definitions. An explicitly empty list can prune every eligible watchlist.
    - `TOPIC_MONITOR_MAX_SCAN_CHARS`: max scanned characters per text (default `200000`).
    - `TOPIC_MONITOR_DEDUP_SECONDS`: duplicate suppression window (default `300`).
  - Notifications:
    - `MONITORING_NOTIFY_ENABLED`: `true|false` (default `false`).
    - `MONITORING_NOTIFY_MIN_SEVERITY`: `info|warning|critical` (default `critical`).
    - `MONITORING_NOTIFY_FILE`: JSONL sink path (default `Databases/monitoring_notifications.log`).
    - `MONITORING_NOTIFY_WEBHOOK_URL`: optional webhook URL.
    - `MONITORING_NOTIFY_MAX_WORKERS`: concurrent remote sends per process (default 1, clamped to 1–32).
    - `MONITORING_NOTIFY_MAX_QUEUE`: waiting channel deliveries per process (default 1000, minimum 1).
    - `MONITORING_NOTIFY_DIGEST_MODE`: `immediate|hourly|daily` (default `immediate`).
    - `MONITORING_NOTIFY_MAX_DIGEST_ITEMS_PER_RECIPIENT` keeps the newest waiting items per recipient (default 1000).
    - Optional email (Phase 1 best‑effort): `MONITORING_NOTIFY_SMTP_HOST`, `MONITORING_NOTIFY_SMTP_PORT`, `MONITORING_NOTIFY_SMTP_STARTTLS`, `MONITORING_NOTIFY_SMTP_USER`, `MONITORING_NOTIFY_SMTP_PASSWORD`, `MONITORING_NOTIFY_EMAIL_TO`, `MONITORING_NOTIFY_EMAIL_FROM`.
    - By default, topic alert email requires STARTTLS. The SMTP server certificate must match the configured host and chain to a trusted authority. If the upgrade fails, the worker makes up to three attempts and skips login and delivery on each failed attempt.
    - Set `MONITORING_NOTIFY_SMTP_STARTTLS=false` only for an explicitly trusted plaintext relay. This allows both credentials and alert details to travel unencrypted. An unrecognized option keeps STARTTLS enabled.

- Concurrency & Performance
  - All synchronous and async producers in a process share one FIFO evaluation worker across users. It starts on the first eligible signal. A stream keeps admission order and its original chunk IDs and sequence numbers.
  - At most 128 evaluations and 16,777,216 text characters can be outstanding in a process, including the running item. When either limit would be exceeded, the newest signal is dropped whole. Delivery is best effort, with no replay. Direct calls to `evaluate_and_alert` run inline.
  - Drop warnings report cumulative counts at powers of two. The executor shutdown log reports accepted, pending, completed, failed, cancelled and dropped counts, plus pending text characters. Rejections during shutdown and failed worker starts count as drops. Empty, disabled or inapplicable signals never enter these counts.
  - Application shutdown cancels queued evaluations and lets the running one finish. New background submissions are declined during shutdown. A subsequent lifespan starts a fresh worker on demand.
  - Scanning uses overlapping windows. A streaming chunk computes one SimHash after the first match, and each watchlist and rule keeps independent deduplication history.
  - Webhook/email sends use daemon threads and tenacity retries; failures are non‑blocking.
  - JSONL writes use a process-local lock. Newly created files request owner-only permissions. Existing file permissions and external log forwarding require operator review.
  - Changing the enabled state, file or webhook invalidates queued webhook sends and retries in that process. An already started request may finish. Each stored digest item keeps a fingerprint of its file and webhook, and only a service with the same destination delivers it, also after a restart or in another process. Disabling keeps waiting digests, and enabling again with the same destination sends them. Items for other destinations, and those stored before this field existed, are removed when digests are next sent, once they are a week past due; a warning gives their count.
  - See the [Watchlist delivery checklist](../../../../Docs/Operations/Phase_11_access_review.md) before enabling shared monitoring.

- Error Handling & Safety
  - Rule compilation is guarded; invalid rules are skipped with warnings.
  - Alert metadata is JSON‑encoded/decoded with fallback on parse failures.
  - Admin endpoints use claim-first authorization (`get_auth_principal` + `RequireRole("admin")` / `RequirePermission(...)`) and validate inputs.

- Permission Model
  - `/api/v1/monitoring/*` routes require `system.logs`. These routes expose operational watchlist, alert, and notification APIs under the non-`/admin` prefix.
  - `/api/v1/admin/monitoring/*` routes inherit the admin role gate from the parent admin router. Use this surface for shared alert-rule administration, overlay mutations, and alert history.
  - Public monitoring means non-`/admin` prefix, not anonymous access. There is no unauthenticated public monitoring surface.

## 3. Developer-Related/Relevant Information for Contributors

- Folder Structure
  - `topic_monitoring_service.py` — load/compile rules, evaluate text, persist alerts, call notifier.
  - `notification_service.py` — JSONL sink + optional webhook/email stubs with retries and severity thresholding.
  - DB: `DB_Management/TopicMonitoring_DB.py` — SQLite wrapper for `topic_alerts`.
- Extension Points
  - Add new delivery channels by extending `NotificationService` (e.g., queue, provider SDK). Keep sends best‑effort and non‑blocking.
  - Expand scopes/team/org support by enriching `_applicable_watchlists(...)`.
- Tests
  - Topic monitoring flow: tldw_Server_API/tests/Monitoring/test_topic_monitoring.py:1
  - Notification thresholds and file sink: tldw_Server_API/tests/Monitoring/test_notification_service.py:1
  - Metrics JSON/Prometheus shape (observability): tldw_Server_API/tests/Monitoring/test_metrics_endpoints.py:1
- Local Dev Tips
  - Enable notifications locally with `MONITORING_NOTIFY_ENABLED=true` and set `MONITORING_NOTIFY_FILE` to a temp path to inspect JSONL.
  - Reading recent events and settings requires `system.logs`. Updating notification settings and sending tests also require `system.configure` and write scope for an API key. A returned webhook mask preserves the destination on update. An empty string clears it.
  - Use `/api/v1/admin/monitoring/*` only for shared admin-only alert rules, overlay mutations, and alert history.
  - In local AuthNZ tests, grant `SYSTEM_LOGS` from `tldw_Server_API.app.core.AuthNZ.permissions`; reload via `/api/v1/monitoring/reload` after file edits.
- Pitfalls & Gotchas
  - Webhook/email sends are best‑effort and may be disabled in restricted environments; rely on JSONL for auditability.
  - Public alert mutation endpoints return the authoritative merged alert state in `{status, id, item}`.
  - `read` marks the runtime alert as read without setting `acknowledged_at`; `acknowledge` records `acknowledged_at`; `dismiss` records `dismissed_at`.
  - The AuthNZ transaction commits the overlay and its action history together. External audit delivery is best effort. A failed history write rolls the overlay back.
  - After AuthNZ commits, read, acknowledge and dismiss also set the runtime read flag. If that write fails, the alert can remain in unread-only results. Retry the same request as the same actor to finish the write. A retry preserves the first runtime read timestamp and reuses the actor’s committed history entry, even if another reader has acted since.
  - For assignment, snooze and severity, a repeat of the same actor’s latest action on that field reuses the existing result while the field still matches. A later reversal and reapplication count as distinct changes. Equivalent snooze instants reuse the original event even when the UTC offset changes. SQLite history uses UTC microseconds and keeps older whole-second entries in chronological order.
  - Admin overlay mutation endpoints require runtime-backed `alert:<id>` identities; overlay-only identities are rejected before state or history events are written.
  - Large texts are truncated for scanning; test your rules with realistic snippets.
  - Regex complexity can impact performance; prefer literals or well‑scoped regexes.
