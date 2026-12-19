# Admin UI API Reference

All endpoints are accessed through the client-side proxy at `/api/proxy/{path}` which forwards to the backend at `NEXT_PUBLIC_API_URL/api/v1/{path}`. Every `/admin/*` endpoint requires platform admin authentication (JWT or API key via httpOnly cookie).

The API client lives in `lib/api-client.ts` and uses `lib/http.ts` for request plumbing.

---

## 1. Dashboard & Stats

### GET /admin/stats
Returns aggregate dashboard statistics (user count, org count, request totals).

**Response:** `{ users: number, orgs: number, ... }`

### GET /admin/stats/realtime
Returns live session and token counters.

**Response:** `{ active_sessions: number, tokens_today: { prompt: number, completion: number, total: number } }`

### GET /admin/activity
Returns activity in chronological UTC buckets, including the current hour or day.

The `days` query parameter accepts 1 through 30 and defaults to 7. Set `granularity` to
`hour` for 24 buckets per day or `day` for one per day. The default `auto` uses hourly
buckets for one day and daily buckets for longer windows.

The response object contains `days`, the resolved `granularity`, `points` and `warnings`.
Each point includes `date`, the UTC `bucket_start`, `requests`, and the number of distinct
`users` who created sessions in the bucket.

- `request_metrics_partial` means request counts are lower bounds. They cover only the
  responding worker’s retained samples since its last restart. A zero can mean missing history.
- `request_metrics_unavailable` and `user_metrics_unavailable` identify failures reading
  the request and session series independently.

---

## 2. User Management

### GET /admin/users
Paginated user list.

**Query:** `page`, `limit`, `search`, `role`, `status`

**Response:** `{ items: UserWithKeyCount[], total, page, limit, pages }`

### POST /admin/users
Create a new user.

**Body:** `{ username, email, password, role, ... }`

### GET /admin/users/{userId}
Get single user details.

**Response:** `User`

### PUT /admin/users/{userId}
Update user fields.

**Body:** `{ username?, email?, role?, is_active?, ... }`

### DELETE /admin/users/{userId}
Delete a user. Privileged action.

**Body:** `{ reason: string, admin_password?: string }`

### POST /admin/users/{userId}/reset-password
Reset a user's password.

**Body:** `{ temporary_password: string, force_password_change?: boolean, reason: string, admin_password?: string }`

### POST /admin/users/{userId}/security-unlock
Clear a user's account security lock. Privileged action. API keys created in the 7 days before the lock stay suspended until the user restores them.

**Body:** `{ reason: string, admin_password?: string }`

**Response:** `{ unlocked: boolean }` (`false` when the account was not locked)

### GET /admin/users/{userId}/org-memberships
List organizations the user belongs to.

**Response:** `OrgMembership[]`

### GET /admin/users/{userId}/team-memberships
List teams the user belongs to.

**Response:** `TeamMembership[]`

### GET /admin/users/{userId}/effective-permissions
Resolved permission set for the user.

**Response:** `EffectivePermissionsResponse`

### GET /admin/users/{userId}/sessions
List active sessions for a user.

### DELETE /admin/users/{userId}/sessions/{sessionId}
Revoke a specific session.

**Body:** `{ reason: string, admin_password?: string }`

### POST /admin/users/{userId}/sessions/revoke-all
Revoke all sessions for a user.

**Body:** `{ reason: string, admin_password?: string }`

### GET /admin/users/{userId}/mfa
Get MFA enrollment status.

### POST /admin/users/{userId}/mfa/disable
Disable MFA for a user.

**Body:** `{ reason: string, admin_password?: string }`

### POST /admin/users/{userId}/mfa/require
Set MFA requirement.

With `require_mfa: true`, the user's password or SSO sign-in answers an MFA challenge that enrols an authenticator when the account has none, and `POST /auth/mfa/disable` is refused (403 `mfa_required_by_admin`). Existing sessions and API keys keep working.

**Body:** `{ require_mfa: boolean, reason: string, admin_password?: string }`

### GET /users/me
Get current authenticated user. Not admin-scoped.

### POST /admin/users/invite
Send an invitation email.

**Body:** `{ email: string, role: string, expiry_days?: number }`

### GET /admin/users/invitations
List pending invitations.

**Query:** `status`, `page`, `limit`

### DELETE /admin/users/invitations/{invitationId}
Revoke a pending invitation.

### POST /admin/users/invitations/{invitationId}/resend
Resend an invitation email.

---

## 3. Registration Codes

### GET /admin/registration-settings
Current registration settings (open/closed, code-required, etc.).

### POST /admin/registration-settings
Update registration settings.

### GET /admin/registration-codes
List registration codes.

**Query:** `include_expired` (boolean, default false)

**Response:** `RegistrationCode[]`

### POST /admin/registration-codes
Create a new registration code.

### DELETE /admin/registration-codes/{codeId}
Delete a registration code.

---

## 4. API Key Management

### GET /admin/api-keys/inventory

Returns a page of authorized key metadata, the filtered total, and scope-wide hygiene counts.
The page accepts `org_id`, `owner_id`, `status`, `q`, `created_before`, `hygiene`, `page` and `limit` (1–100).
Set `include_usage=true` to include tokens and estimated USD cost from the retained LLM request ledger for keys on this page.
A missing key in the usage map has no recorded usage. A null map means attribution was unavailable or omitted.
Scoped operators can read owners in organizations where both have active memberships.

### GET /admin/users/{userId}/api-keys
List API keys for a user.

**Query:** `include_revoked` (boolean)

**Response:** `ApiKey[]`

### POST /admin/users/{userId}/api-keys
Create an API key for a user.

**Response:** `ApiKeyMutationResponse` (includes the raw key, shown once)

### POST /admin/users/{userId}/api-keys/{keyId}/rotate
Rotate an API key. Returns new key value.

**Response:** `ApiKeyMutationResponse`

### DELETE /admin/users/{userId}/api-keys/{keyId}
Revoke an API key.

### GET /admin/api-keys/{keyId}/audit-log
Audit trail for a specific key.

### GET /admin/api-keys/{keyId}/usage
Returns usage for a registered key identified by its numeric directory ID or embedded key identifier. Platform administrators can read any uniquely identified key. An organization administrator must have an active membership in an organization where the key owner also has an active membership. An unknown, ambiguous or out-of-scope identifier returns `404`.

**Response:** `ApiKeyUsageSummary`

### GET /admin/api-keys/usage/top
Platform administrators can read the global ranking by token consumption.

**Query:** `limit` (int, default 10)

**Response:** `ApiKeyUsageTopResponse`

---

## 5. Organizations

### GET /admin/orgs
List all organizations.

**Query:** `page`, `limit`, `search`

### GET /orgs/{orgId}
Get a single organization.

**Response:** `Organization`

### POST /admin/orgs
Create an organization.

### PATCH /orgs/{orgId}
Update organization fields.

### DELETE /orgs/{orgId}
Delete an organization.

### GET /admin/orgs/{orgId}/members
List organization members.

**Response:** `OrgMember[]`

### POST /admin/orgs/{orgId}/members
Add a member to an organization.

### DELETE /admin/orgs/{orgId}/members/{userId}
Remove a member.

### PATCH /admin/orgs/{orgId}/members/{userId}
Update a member's role within the org.

### POST /orgs/{orgId}/invite
Invite a user to an organization.

### GET /orgs/{orgId}/invites
List pending org invites.

### GET /admin/orgs/{orgId}/watchlists/settings
Get org-specific watchlist settings.

**Response:** `WatchlistSettings`

### PATCH /admin/orgs/{orgId}/watchlists/settings
Update org watchlist settings.

---

## 6. Teams

### GET /admin/orgs/{orgId}/teams
List teams in an organization.

**Response:** `Team[]`

### POST /admin/orgs/{orgId}/teams
Create a team.

### PATCH /orgs/{orgId}/teams/{teamId}
Update a team.

### DELETE /orgs/{orgId}/teams/{teamId}
Delete a team.

### GET /admin/teams/{teamId}
Get team details.

### GET /admin/teams/{teamId}/members
List team members.

### POST /admin/teams/{teamId}/members
Add a member to a team.

**Body:** `{ email: string, role?: string }` or `{ user_id: number, role?: string }`

### PATCH /admin/teams/{teamId}/members/{memberId}
Update a team member's role.

### DELETE /admin/teams/{teamId}/members/{memberId}
Remove a team member.

---

## 7. Roles & Permissions (RBAC)

### GET /admin/roles
List all roles.

### GET /admin/roles/{roleId}
Get a single role.

### POST /admin/roles
Create a role.

### PUT /admin/roles/{roleId}
Update a role.

### DELETE /admin/roles/{roleId}
Delete a role.

### GET /admin/roles/{roleId}/permissions
List permissions assigned to a role.

### POST /admin/roles/{roleId}/permissions/{permissionId}
Assign a permission to a role.

### DELETE /admin/roles/{roleId}/permissions/{permissionId}
Remove a permission from a role.

### GET /admin/roles/{roleId}/users
List users with a given role.

### GET /admin/permissions
List all permissions.

### GET /admin/permissions/{permId}
Get a single permission.

### POST /admin/permissions
Create a permission.

### PUT /admin/permissions/{permId}
Update a permission.

### DELETE /admin/permissions/{permId}
Delete a permission.

### GET /admin/tool-permissions
List tool-level permissions.

### POST /admin/tool-permissions
Assign a tool permission.

### GET /admin/roles/{roleId}/permissions/tools
List tool permissions for a role.

### POST /admin/roles/{roleId}/permissions/tools/batch
Batch-grant tool permissions.

**Body:** `{ tools: string[] }`

### POST /admin/roles/{roleId}/permissions/tools/batch/revoke
Batch-revoke tool permissions.

**Body:** `{ tools: string[] }`

### POST /admin/roles/{roleId}/permissions/tools/prefix/grant
Grant tool permissions by prefix.

**Body:** `{ prefix: string }`

### POST /admin/roles/{roleId}/permissions/tools/prefix/revoke
Revoke tool permissions by prefix.

**Body:** `{ prefix: string }`

---

## 8. User Permission Overrides

### GET /admin/users/{userId}/overrides
List permission overrides for a user.

### POST /admin/users/{userId}/overrides
Add a permission override.

**Body:** `{ permission_id: number, grant: boolean }`

### DELETE /admin/users/{userId}/overrides/{permissionId}
Remove a permission override.

---

## 9. Rate Limiting

### POST /admin/roles/{roleId}/rate-limits
Set rate limits for a role.

**Body:** `{ resource: string, limit_per_min?: number, burst?: number }`

### DELETE /admin/roles/{roleId}/rate-limits
Clear rate limits for a role.

### GET /admin/users/{userId}/rate-limits
Get rate limits for a user.

### POST /admin/users/{userId}/rate-limits
Set rate limits for a user.

**Body:** `{ resource: string, limit_per_min?: number, burst?: number }`

### GET /admin/rate-limits/summary
Aggregated rate-limit summary.

### GET /admin/rate-limit-events
Optional time-windowed rate-limit events endpoint. On deployments without this route, Resource Governor displays cumulative rejection counters from the metrics scrape.

---

## 10. Provider Secrets (BYOK)

### GET /admin/users/{userId}/byok-keys
List BYOK keys for a user.

### GET /admin/byok/usage
Returns a bounded page of per-user, per-provider requests, tokens and USD costs recorded with `credential_source=user`. The default window is 30 days. Use `org_id` to restrict the report to recorded billing organization IDs, and `limit` and `offset` to page through matching groups. Missing source or user/provider attribution is reported in `unattributed_requests`. No current key details are used. Process counters displayed on the BYOK dashboard are platform-wide.

### GET /admin/keys/users/{userId}
Admin view of user BYOK keys.

### POST /admin/users/{userId}/byok-keys
Create a BYOK key for a user.

### DELETE /admin/users/{userId}/byok-keys/{provider}
Delete a user BYOK key.

### GET /admin/orgs/{orgId}/byok-keys
List BYOK keys for an org.

**Response:** `ProviderSecret[]`

### POST /admin/orgs/{orgId}/byok-keys
Create a BYOK key for an org.

### DELETE /admin/orgs/{orgId}/byok-keys/{provider}
Delete an org BYOK key.

### GET /users/keys/openai/oauth/status
OpenAI OAuth connection status. Not admin-scoped.

### POST /users/keys/openai/oauth/authorize
Start OpenAI OAuth flow.

### POST /users/keys/openai/oauth/refresh
Refresh OpenAI OAuth token.

### DELETE /users/keys/openai/oauth
Disconnect OpenAI OAuth.

### POST /users/keys/openai/source
Switch OpenAI credential source.

**Body:** `{ auth_source: "api_key" | "oauth" }`

### GET /admin/keys/shared
List shared provider keys.

**Query:** `scope_type`, `scope_id`, `provider`

### POST /admin/keys/shared
Create a shared provider key.

**Body:** `{ scope_type: string, scope_id: number, provider: string, api_key: string }`

### DELETE /admin/keys/shared/{scopeType}/{scopeId}/{provider}
Revoke a shared provider key and record the acting administrator, scope, provider and reason.
Send a JSON body with a `reason` of 8–500 characters. Multi-user and enterprise sessions
also require the acting administrator's `admin_password` or a valid `admin_reauth_token`.

### POST /admin/keys/shared/test
Test a shared provider key. Successful validation updates only `last_used_at` on the tested credential. If it was rotated or revoked during the request, the replacement retains its own usage and modification timestamps.

**Body:** `{ scope_type: string, scope_id: number, provider: string, model?: string }`

### POST /admin/byok/validation-runs
Create a BYOK validation run.

### GET /admin/byok/validation-runs
List BYOK validation runs.

### GET /admin/byok/validation-runs/{runId}
Get a single validation run.

---

## 11. Budgets

### GET /admin/budgets
List org budgets.

### PUT /admin/budgets/{orgId}
Update a budget. `budgets.provider_budgets` maps a provider to optional `day_usd` and `month_usd` caps. A null provider entry removes its cap. Omitted providers retain their settings. Falls back to POST if 404/405.

---

## 12. ACP (Agent Client Protocol)

### GET /admin/acp/sessions
List ACP sessions. The standalone Sessions view pages through the filtered results and exports the current page. It resolves the distinct owners displayed on that page through `GET /admin/users/{userId}`.

**Query:** `agent_type`, `status`, `limit`, `offset`

### GET /admin/acp/sessions/{sessionId}/usage
Get token usage for a session.

### POST /admin/acp/sessions/{sessionId}/close
Close an active session.

### PATCH /admin/acp/sessions/{sessionId}/budget
Set session token budget.

**Body:** `{ token_budget: number, auto_terminate_at_budget?: boolean }`

### GET /admin/acp/agents
List agent configurations.

### GET /admin/acp/agents/{configId}
Get a single agent config.

### POST /admin/acp/agents
Create an agent config in the shared ACP sessions database. Workers using the same database see the same configuration after a restart. Runtime registry entries have their own lifecycle.

### PATCH /admin/acp/agents/{configId}
Update the supplied agent fields. Set `default_token_budget` and `default_auto_terminate_at_budget` at the top level. A supplied `parameters` object replaces that object.

### PUT /admin/acp/agents/{configId}
Replace the agent configuration using the creation payload. Omitted optional settings take their defaults.

### DELETE /admin/acp/agents/{configId}
Delete an agent config.

### GET /admin/acp/agents/metrics
Aggregated metrics per agent type.

**Response:** `{ items: [{ agent_type, session_count, active_sessions, total_prompt_tokens, total_completion_tokens, total_tokens, total_messages, last_used_at }] }`

### GET /admin/acp/permission-policies
List ACP permission policies.

### POST /admin/acp/permission-policies
Create an ACP permission policy.

### PATCH /admin/acp/permission-policies/{policyId}
Update the supplied policy fields. Omitted organization, team and rules retain their stored values.

### PUT /admin/acp/permission-policies/{policyId}
Replace the policy using the creation payload. Omitted optional settings take their defaults.

### DELETE /admin/acp/permission-policies/{policyId}
Delete an ACP permission policy.

---

## 13. Monitoring & Alerts

### GET /monitoring/watchlists
List watchlists.

### POST /monitoring/watchlists
Create a watchlist.

### PUT /monitoring/watchlists/{watchlistId}
Update a watchlist.

### DELETE /monitoring/watchlists/{watchlistId}
Delete a watchlist.

### GET /monitoring/alerts
List active alerts.

### GET /admin/monitoring/alerts/history
Alert history.

### GET /admin/monitoring/alert-rules
List alert rules.

### POST /admin/monitoring/alert-rules
Create an alert rule.

### DELETE /admin/monitoring/alert-rules/{ruleId}
Delete an alert rule.

### POST /monitoring/alerts/{alertId}/acknowledge
Acknowledge an alert.

### DELETE /monitoring/alerts/{alertId}
Dismiss an alert.

### POST /admin/monitoring/alerts/{alertIdentity}/assign
Assign an alert to a user.

### POST /admin/monitoring/alerts/{alertIdentity}/snooze
Snooze an alert.

### POST /admin/monitoring/alerts/{alertIdentity}/escalate
Escalate an alert.

### GET /monitoring/metrics
Returns retained observations on the responding API process. Send ISO timestamps with a UTC offset in `start` (inclusive) and `end` (exclusive). `granularity` accepts `1m`, `5m`, `15m`, `1h`, `6h` or `1d`, up to 512 intervals per request. Each `items` entry includes the latest actual measurement per series in its interval. Missing observations are omitted. Retention follows the process metrics ring and resets on restart.

Host percentages and HTTP requests per second are recorded during resource sampling. Active connections measure the AuthNZ database pool where available. Queue depth is ready plus scheduled Jobs from observed unfiltered stats and requires the same role and domain access as those stats. `series=queue_depth` requests just that series.

### GET /monitoring/notifications/settings
Get notification settings.

### PUT /monitoring/notifications/settings
Update notification settings.

### POST /monitoring/notifications/test
Send a test notification.

### GET /monitoring/notifications/recent
Recent notifications.

---

## 14. Health & Metrics

### GET /health
Overall backend health.

### GET /health/metrics
Health metrics.

### GET /health/security
Security health assessment.

**Response:** `SecurityHealthData`

### GET /llm/health
LLM subsystem health.

### GET /audio/health
TTS subsystem health.

### GET /audio/transcriptions/health
STT subsystem health.

### GET /embeddings/health
Embeddings subsystem health.

### GET /rag/health
RAG subsystem health.

### GET /metrics
System metrics (JSON).

### GET /metrics/text
System metrics (Prometheus text format).

---

## 15. System Dependencies

### GET /admin/dependencies
List backend dependencies and their status.

**Response:** `SystemDependenciesResponse`

### GET /admin/dependencies/{name}/uptime
Uptime stats for a dependency.

**Query:** `days` (int, default 7)

**Response:** `DependencyUptimeStats`

---

## 16. Incidents

### GET /admin/incidents
List incidents.

**Response:** `IncidentsResponse`

### POST /admin/incidents
Create an incident.

**Response:** `IncidentItem`

### PATCH /admin/incidents/{incidentId}
Update an incident.

**Response:** `IncidentItem`

### POST /admin/incidents/{incidentId}/events
Add an event to an incident timeline.

**Response:** `IncidentItem`

### DELETE /admin/incidents/{incidentId}
Delete an incident.

### POST /admin/incidents/{incidentId}/notify
Notify stakeholders about an incident. Each recipient has a durable outcome. An interrupted SMTP submission with no acknowledgement returns `unknown`. Targeted retry includes only recipients with a confirmed failure.

**Body:** `{ recipients: string[], message?: string }`

**Response:** `IncidentNotifyResponse`

### GET /admin/incidents/metrics/sla
SLA metrics across incidents.

**Response:** `{ total_incidents, resolved_count, acknowledged_count, avg_mtta_minutes, avg_mttr_minutes, p95_mtta_minutes, p95_mttr_minutes }`

---

## 17. Webhooks

### GET /admin/webhooks
List webhooks.

**Response:** `WebhookListResponse`

### POST /admin/webhooks
Create a webhook.

**Body:** `{ url: string, events: string[], enabled?: boolean }`

**Response:** `WebhookCreateResponse`

### PATCH /admin/webhooks/{webhookId}
Update a webhook.

**Body:** `{ url?: string, events?: string[], enabled?: boolean }`

**Response:** `WebhookItem`

### DELETE /admin/webhooks/{webhookId}
Delete a webhook.

### GET /admin/webhooks/{webhookId}/deliveries
List deliveries for a webhook.

**Query:** `limit` (int, default 50)

**Response:** `WebhookDeliveryListResponse`

### POST /admin/webhooks/{webhookId}/test
Send a test delivery.

**Response:** `WebhookDeliveryItem`

---

## 18. Email Delivery Log

### GET /admin/email/deliveries
List email delivery records.

**Query:** `limit`, `offset`, `status`

**Response:** `EmailDeliveryListResponse`

---

## 19. Audit Logs

### GET /admin/audit-log
Paginated audit log entries.

Use `limit` (up to 1,000) and `offset` for pagination. Filter by `org_id`, `user_id`, `resource`, `start`, `end`, or `action` (exact or trailing `*` prefix). The `action_group` presets are `destructive`, `login`, `security`, and `admin`. Use `admin_users_only=true` for actions by an administrator. Counts and pages apply the same filters and organization scope.

**Response:** `{ entries: AuditLog[], total, limit, offset }`

---

## 20. Errors & Rate Limits

### GET /admin/errors/breakdown
Error breakdown by category/endpoint.

### GET /admin/rate-limits/summary
Rate-limit summary across the system.

---

## 21. Configuration

### GET /setup/status
Setup wizard status.

### GET /setup/config
Current configuration.

### POST /setup/config
Update configuration.

### GET /admin/config/effective
Effective (merged) configuration.

### GET /admin/config/profiles
List saved config profiles.

### POST /admin/config/profiles/snapshot
Snapshot current config as a named profile.

**Body:** `{ name: string, description?: string }`

### GET /admin/config/profiles/{name}
Get a config profile.

### POST /admin/config/profiles/{name}/restore
Restore a saved profile.

### DELETE /admin/config/profiles/{name}
Delete a saved profile.

### PUT /admin/config/sections/{section}
Update a configuration section.

**Body:** `{ values: Record<string, string> }`

### GET /admin/config/export
Export full configuration.

### POST /admin/config/import
Import configuration sections.

**Body:** `{ sections: Record<string, Record<string, string>> }`

---

## 22. LLM Providers

### GET /llm/providers
List configured LLM providers. Not admin-scoped.

### GET /admin/llm/providers/overrides
List provider overrides.

### GET /admin/llm/providers/overrides/{provider}
Get override for a provider.

### PUT /admin/llm/providers/overrides/{provider}
Set override for a provider. `is_enabled: false` refuses the provider on every key; `allowed_models` lists the models the server's key offers (a user's own key may run others); `denied_models` lists models refused on every key, and wins when a model is on both lists. An empty list clears it.

### DELETE /admin/llm/providers/overrides/{provider}
Remove override for a provider.

### POST /admin/llm/providers/test
Test a provider connection.

### GET /admin/llm/providers/health
Health status of all LLM providers.

---

## 23. System Ops

### GET /admin/system/logs
Paginated system logs.

The server applies an exact `request_id` and the permitted user and organization scope before counting and paging. Use `query_mode=regex` with `query` to search message, logger, module, function, and request ID. Regex patterns are case-sensitive, limited to 256 characters, and time-bounded. The default `literal` mode searches message substrings.

### GET /admin/maintenance
Get maintenance mode status.

### PUT /admin/maintenance
The optional `reason` field records the operator’s explanation on the maintenance audit event.
Enable or disable maintenance mode.

### GET /admin/feature-flags
List feature flags.

### PUT /admin/feature-flags/{flagKey}
Create or update a feature flag.

### DELETE /admin/feature-flags/{flagKey}
Scope and target IDs select the override. An optional JSON body containing `reason` records the operator’s explanation alongside that scope.
Delete a feature flag.

---

## 24. Data Ops

### GET /admin/audit-log/export and GET /admin/users/export

The Data Ops preview requests one JSON row to count matches under the current filters and organization. Choose up to 1,000 rows per download and use the slice controls to reach subsequent rows. Each link fixes the format, filters, offset and limit. The count reflects the data at preview time. Concurrent changes can shift later offset-based downloads. The browser handles the response and its server-supplied filename directly. Cancelling a preview or download cancels the upstream request. A completed server-side batch is bounded by the selected limit.

### GET /admin/backups
List backups.

**Response:** `BackupsResponse`

### POST /admin/backups
Create a backup.

### POST /admin/backups/{backupId}/restore
Restore from a backup.

### GET /admin/backup-schedules
List backup schedules.

**Response:** `BackupScheduleListResponse`

### POST /admin/backup-schedules
Create a backup schedule.

### PATCH /admin/backup-schedules/{scheduleId}
Update a backup schedule.

### POST /admin/backup-schedules/{scheduleId}/pause
Pause a schedule.

### POST /admin/backup-schedules/{scheduleId}/resume
Resume a schedule.

### DELETE /admin/backup-schedules/{scheduleId}
Delete a schedule.

### GET /admin/retention-policies
List retention policies.

**Response:** `RetentionPoliciesResponse`

### POST /admin/retention-policies/{policyKey}/preview
Preview impact of a retention policy change.

**Response:** `RetentionPolicyPreviewResponse`

### PUT /admin/retention-policies/{policyKey}
Update a retention policy.

### POST /admin/data-subject-requests/preview
Preview a data subject request.

### GET /admin/data-subject-requests
List data subject requests.

### POST /admin/data-subject-requests
Create a data subject request (GDPR right-to-erasure, export, etc.).

---

## 25. Jobs

### GET /jobs/list
List background jobs.

**Query:** `status`, `domain`, `queue`, `limit`, `offset`

### GET /jobs/{jobId}
Get job details.

### GET /jobs/throughput

Returns the count of distinct completed jobs in the last 24 hours and mean processing time in seconds for jobs with valid start and completion times. The count includes live and archived jobs in the permitted domain, queue and job type. Missing duration samples return null. Recent-table status and limit only affect the table. Click Apply filters to commit edited filters. Failed panel reads can be retried independently.

### GET /jobs/stats
Job queue statistics.

### GET /jobs/stale
List stale/stuck jobs.

### POST /jobs/batch/cancel
Cancel jobs in bulk.

**Header:** `X-Confirm: true`

### POST /jobs/retry-now
Retry failed jobs immediately.

### POST /jobs/batch/requeue_quarantined
Requeue quarantined jobs.

**Header:** `X-Confirm: true`

### GET /jobs/sla/policies

Returns an array of policies keyed by `domain`, `queue`, and `job_type`. The same three query filters are available for the list and breaches. A scoped Jobs administrator must supply their authorized domain.

### POST /jobs/sla/policy

Creates or updates the matching policy. `max_queue_latency_seconds` and `max_duration_seconds` are optional integer thresholds. A null threshold has no limit. `enabled` controls breach detection.

### DELETE /jobs/sla/policy

The JSON body identifies the policy by `domain`, `queue`, and `job_type`.

### GET /jobs/sla/breaches

Lists queued or processing jobs that currently exceed an enabled matching policy. Each row includes `job_id` and `breach_kinds`.

### GET /jobs/{jobId}/attachments

Lists attachment metadata for the selected job in the requested domain. Pass `job_uuid` to keep the selection anchored to the same job after archiving. Each row includes `id`, `kind`, `content_text`, `url`, and `created_at`. Historical attachment rows without a verified job UUID stay in storage and are excluded from this response.

### POST /jobs/{jobId}/attachments

Appends JSON metadata with `kind` and optional `content_text` and `url`. Pass the job's domain and UUID in the query to bind the attachment to the selected job.

### POST /admin/jobs/crypto/rotate
Rotate job encryption keys.

---

## 26. Usage Analytics

### GET /admin/usage/daily
Daily usage data.

### GET /admin/usage/top
Top users by usage.

### GET /admin/llm-usage/summary
LLM usage summary.

### GET /admin/llm-usage
Detailed LLM usage records.

### GET /admin/llm-usage/top-spenders
Top LLM spenders.

### GET /admin/router-analytics/{subpath}
All usage tabs and their filter choices accept the active organization through `org_id`. Omitting it uses the principal’s authorized aggregate. The standalone page reloads metadata on an organization switch or explicit refresh.
Router analytics. Subpaths: `status`, `status/breakdowns`, `quota`, `providers`, `access`, `network`, `models`, `conversations`, `log`, `meta`.

---

## 27. Resource Governor

### GET /resource-governor/policy
Read the active store and snapshot version. Use `include=ids` for identifiers or `include=full` for effective policy documents. File-backed policies are read-only in the admin UI.

### POST /resource-governor/audiences
Estimate the eligible users and their LLM requests in the last 24 hours for up to 200 explicit audience selectors in one request. The server counts user-grouped usage and batches membership reads within the administrator's organization scope. Send `user_id` for an on-demand membership lookup. A missing source produces a null measure. Limiter dimensions such as `scopes: ["user"]` identify counters and do not establish an audience estimate.

### GET /resource-governor/policies
List database-backed identifiers, versions, and update times. Add `include_payload=true` to return the complete configured documents alongside their versions.

### PUT /resource-governor/policy/{policyId}
Send `payload` as the complete policy document. Use `mode=create` to insert an unused identifier or `mode=update` with the displayed `version` to replace that revision. A competing write returns HTTP 409. The active database store accepts these editor operations.

### DELETE /resource-governor/policy/{policyId}
Send the displayed `version` as a query parameter to delete that revision. Review the returned `deleted` count.

---

## 28. Billing & Plans

### GET /admin/billing/capabilities
Reports the hosted plan, feature registry, and onboarding HTTP methods active on this deployment. Standalone subscription reporting has its own schema check. The browser billing setting enables the screens, and these method capabilities govern hosted controls.

### GET /admin/billing/analytics
Revenue analytics from the hosted ledger. A measured empty ledger returns zero. Disabled billing or a failed ledger read returns HTTP 503, and the standalone page offers a retry.

**Response:** `BillingAnalytics`

### GET /billing/plans
List billing plans.

**Response:** `Plan[]`

### GET /billing/plans/{planId}
Get a single plan.

### POST /billing/plans
Create a plan.

**Body:** `{ name, tier, monthly_price_cents, included_token_credits, overage_rate_per_1k_tokens_cents, stripe_product_id?, stripe_price_id?, features?, is_default? }`

### PUT /billing/plans/{planId}
Update a plan.

### DELETE /billing/plans/{planId}
Delete a plan.

### GET /admin/billing/subscriptions
List subscriptions with joined organization and plan details. Supply `status` or `plan_id` to narrow the ledger and `limit` and `offset` to page through it. The response contains `items` and the full matching `total`. The standalone list labels its current-page export, while the dashboard and organization directory account for all pages. Plan-deletion previews read the active and trialing totals for the selected plan.

### GET /billing/orgs/{orgId}/subscription
Get an org's subscription.

### POST /billing/orgs/{orgId}/subscription
Create a subscription (may return Stripe checkout URL).

**Body:** `{ plan_id: string, trial_days?: number }`

### PUT /billing/orgs/{orgId}/subscription
Change subscription plan.

**Body:** `{ plan_id: string }`

### DELETE /billing/orgs/{orgId}/subscription
Cancel a subscription.

### GET /billing/orgs/{orgId}/usage
Org usage summary.

**Query:** `period`

**Response:** `OrgUsageSummary`

### GET /billing/orgs/{orgId}/invoices
List org invoices.

**Response:** `Invoice[]`

### GET /billing/feature-registry
List feature registry entries.

**Response:** `FeatureRegistryEntry[]`

### PUT /billing/feature-registry
Update the feature registry.

### POST /billing/onboarding
Create an onboarding session (org + subscription).

**Body:** `{ org_name, org_slug, plan_id, owner_email? }`

---

## 29. Compliance

### GET /admin/compliance/posture
MFA and key rotation are measured independently. An unavailable source has null counts and percentage. A measured zero remains numeric. The overall score is null until both sources are available. The historical 20-point audit contribution is an assumed baseline (`audit_basis: "assumed_baseline"`), so the response leaves `audit_logging_enabled` null. Dashboard and email reports use the same measurements.

**Response:** `CompliancePosture`

### GET /admin/compliance/report-schedules
List compliance report schedules. Enabled schedules have a UTC `next_run_at`. The AuthNZ scheduler checks each minute. Daily, weekly and calendar-month schedules keep their original time. An overdue schedule runs once when the worker resumes. `DISABLE_AUTHNZ_SCHEDULER` pauses automatic dispatch.

`last_sent_at` identifies the last confirmed transport success. `last_delivery` includes the attempt time, trigger, and delivery outcome for each recipient. SMTP acceptance of the message counts as sent even if the later QUIT exchange fails. A disconnect while awaiting acceptance leaves the recipient unconfirmed. The worker resumes pending recipients after its ten-minute claim expires. The mock mail provider records simulated recipients separately and leaves the last successful send unchanged. A failed mock mailbox write counts as a failed attempt. Its delivery log entry omits local paths and message content.

**Response:** `{ items: ComplianceReportSchedule[], total: number }`

### POST /admin/compliance/report-schedules
Create a report schedule.

**Body:** `{ frequency: string, recipients: string[], format: string, enabled: boolean }`

### PATCH /admin/compliance/report-schedules/{scheduleId}
Update a report schedule.

### DELETE /admin/compliance/report-schedules/{scheduleId}
Delete a report schedule.

### POST /admin/compliance/report-schedules/{scheduleId}/send-now
Send a scheduled report immediately. Use `?retry_failed=true` to retry confirmed failures using the saved report and current eligible recipients. A conflicting active attempt or an empty retry set returns HTTP 409.

**Response:** `{ sent_count, simulated_count, total_recipients, errors }`

---

## 30. Security

### GET /health/security
Security health data.

**Response:** `SecurityHealthData`

### GET /admin/security/alert-status
Security alert status.

**Response:** `SecurityAlertStatus`

---

## 31. Email Digest Preferences

### GET /admin/digest/preference
Get admin digest preference.

**Response:** `DigestPreference`

### PUT /admin/digest/preference
Set admin digest preference.

**Body:** `{ email: string, frequency: string }`

---

## 32. MCP Servers

### GET /mcp/status
MCP server status.

### GET /mcp/metrics
MCP metrics.

### GET /mcp/tools
List available MCP tools.

### GET /mcp/modules
List MCP modules.

### GET /mcp/modules/health
Module health is keyed by module ID under `health`. Each entry carries `status`, `message`, `checks` and `last_check`.

### GET /mcp/health
Overall MCP health.

---

## 33. Voice Commands & Assistant

### GET /voice/commands
List the current user's commands and built-in commands. The standalone list fetches the catalog once, including disabled commands, and filters by action type and text locally. Filtering scans the loaded commands and their phrases once per filter change. The count and export use the same filtered list. Built-in commands (owner ID 0) support viewing, phrase matching and validation. Editing, toggling and deletion require an owned command.

### GET /voice/commands/{commandId}
Get a voice command.

### POST /voice/commands
Create a voice command.

### PUT /voice/commands/{commandId}
Update a voice command.

### DELETE /voice/commands/{commandId}
Delete a voice command.

### POST /voice/commands/{commandId}/toggle
Enable/disable a voice command.

**Body:** `{ enabled: boolean }`

### POST /voice/commands/{commandId}/validate
Validate a voice command configuration.

### GET /voice/commands/{commandId}/usage
Usage stats for a command.

**Query:** `days`

### GET /voice/sessions
List voice sessions.

### GET /voice/sessions/{sessionId}
Get a voice session.

### DELETE /voice/sessions/{sessionId}
Delete a voice session.

### GET /voice/analytics
Voice analytics summary.

**Query:** `days`, `user_id`

**Response:** `VoiceAnalyticsSummary`

### GET /voice/workflows/templates
List workflow templates.

---

## 34. Virtual API Keys

### GET /admin/users/{userId}/virtual-keys
List virtual keys for a user.

### POST /admin/users/{userId}/virtual-keys
The user detail form creates an LLM virtual key for the selected endpoints. It sends `name` and an explicit, nonempty `allowed_endpoints` array containing `chat.completions`, `embeddings`, or both. The response includes the one-time key. The list returns general key `scope` and `last_used_at` metadata.

### DELETE /admin/users/{userId}/virtual-keys/{keyId}
Delete a virtual key.

---

## 35. Cleanup & Maintenance

### GET /admin/cleanup-settings
Get cleanup settings.

### POST /admin/cleanup-settings
Update cleanup settings.

### GET /admin/notes/title-settings
Get notes title auto-generation settings.

### POST /admin/notes/title-settings
Update notes title settings.

### POST /admin/kanban/fts/optimize?user_id={userId}
Optimize one authorized user's Kanban full-text index. The operation completes synchronously and returns `user_id`, `action` and `status`.

### POST /admin/maintenance/rotation-runs
Create a credential/key rotation run.

### GET /admin/maintenance/rotation-runs
List rotation runs.

### GET /admin/maintenance/rotation-runs/{runId}
Get a rotation run.

---

## 36. Debug Tools

### GET /authnz/debug/users/{userId}/keys/{keyId}/budget

Returns the selected record’s name, owning user, UTC-day and rolling 30-day token and USD usage, configured limits and budget status. The operator authenticates with the current session. A missing key for that user returns 404. The legacy `/authnz/debug/api-key-id` and `/authnz/debug/budget-summary` routes inspect the authenticated credential itself.

### POST /admin/debug/resolve-permissions

Send `{ "user_id": 17 }` to read the subject’s roles and effective permissions under the server’s user-scope check.

### POST /admin/debug/validate-token

Send the token in the JSON `token` field. The server decodes the claims and returns separate `decoded` and `signature_verified` fields. This decoder leaves the signature unverified.
