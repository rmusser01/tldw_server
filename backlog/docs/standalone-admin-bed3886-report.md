---
id: DOC-14
title: Standalone admin WebUI audit and finding index at bed3886c
---

Audit of the standalone Next.js administration app at `bed3886c14f123f6ce5b30ef760b64337e71225e`, fetched from `origin/dev` and rechecked before delivery. The 445 tracked files under `admin-ui/` include 233 production or runtime files, 187 test or test-support files, 22 documentation or licensing files and three development-tooling files. The audit covers 46 pages and seven HTTP handlers. Changes in this branch consist of Backlog records.

**86 independently reviewable fixes.** The audit created 85 To Do child tasks and added evidence to existing [TASK-15699](../tasks/task-15699%20-%20Show-and-undo-the-account-lock-in-admin-ui.md). Impact-based priorities are 43 high, 39 medium and 4 low. The tracking task is [TASK-15942](../tasks/task-15942%20-%20Audit-the-standalone-admin-WebUI-on-dev-at-bed3886c.md).

[Production file manifest](standalone-admin-bed3886-manifest.md) · [Module and route coverage](standalone-admin-bed3886-routes.md) · [Verification and gaps](standalone-admin-bed3886-verification.md)

## Recommended order

1. **Protect stored scope and operator intent.** An ACP edit can clear saved organization/team policy scope. A DSR erasure preview for one fixture subject accepted a request for another. The DSR flow queues manual review. Bind drafts, preview and writes to the same resource. [TASK-15942.50](../tasks/task-15942.50%20-%20Preserve-scope-and-budgets-when-editing-ACP-agent-configurations-and-permission-policies.md) · [TASK-15942.33](../tasks/task-15942.33%20-%20Bind-data-erasure-request-confirmation-to-the-reviewed-subject.md) · [TASK-15942.67](../tasks/task-15942.67%20-%20Bind-a-draft-shared-credential-to-the-organization-where-the-form-was-opened.md).
2. **Restore the directory and tenant selector.** Both auth modes received 422 from the Users page and 200 for a valid limit. Seven consumers discard the actual organization-page envelope, including the global switcher. These block other admin workflows. [TASK-15942.1](../tasks/task-15942.1%20-%20Restore-server-pagination-and-filters-on-the-standalone-Users-directory.md) · [TASK-15942.2](../tasks/task-15942.2%20-%20Read-the-paginated-organization-directory-across-the-standalone-admin-UI.md).
3. **Make privileged changes recoverable.** A five-target role change reported four successes and one failure, then cleared the failed selection. Matrix saves can repeat committed writes after a partial failure, and valid Jobs confirmations lose a required proxy header. [TASK-15942.8](../tasks/task-15942.8%20-%20Identify-failed-users-and-retry-only-outstanding-privileged-bulk-actions.md) · [TASK-15942.6](../tasks/task-15942.6%20-%20Reconcile-each-permission-matrix-change-after-a-partial-save.md) · [TASK-15942.32](../tasks/task-15942.32%20-%20Respect-confirmation-and-mutation-results-when-operating-on-one-job.md).
4. **Make financial and operational data trustworthy.** Provider budget caps disappear during request validation. Unavailable billing can look like zero revenue. Both auth modes lost all five dependency results when one probe imported a missing symbol. [TASK-15942.51](../tasks/task-15942.51%20-%20Persist-and-remove-per-provider-organization-budgets-from-the-standalone-editor.md) · [TASK-15942.52](../tasks/task-15942.52%20-%20Distinguish-unavailable-revenue-analytics-from-measured-zero-revenue.md) · [TASK-15942.81](../tasks/task-15942.81%20-%20Keep-one-unavailable-embeddings-check-from-blanking-the-Dependencies-screen.md).
5. **Reduce work on high-cardinality screens.** Address Resource Governor and key inventories, then the RBAC matrix and duplicate polling. [TASK-15942.31](../tasks/task-15942.31%20-%20Bound-Resource-Governor-scope-and-usage-requests-on-load-and-refresh.md) · [TASK-15942.10](../tasks/task-15942.10%20-%20Page-or-batch-the-standalone-API-key-inventory-on-the-server.md) · [TASK-15942.55](../tasks/task-15942.55%20-%20Replace-the-BYOK-usage-page-s-per-user-request-burst-and-sampled-attribution.md) · [TASK-15942.5](../tasks/task-15942.5%20-%20Bound-matrix-and-role-comparison-reads-and-preserve-unknown-grant-state.md) · [TASK-15942.37](../tasks/task-15942.37%20-%20Make-monitoring-history-respect-pause-visibility-and-the-selected-range.md).

## Performance evidence

| Workflow / repeat event | Input and observed work |
| --- | --- |
| Roles matrix, initial load | With two permissions, Chromium recorded four reads for two roles and 14 reads for twelve roles against the mock API. Per load or Refresh the clients call getRoles once, getPermissions once and getRolePermissions R times, independently of the R × P cells. /roles/compare uses the same fan-out. The existing matrix endpoint defaults to 100 roles (maximum 10,000), but retrieves grants across roles. Constrain grants to the returned page before counting a paged read as a scalable alternative. [TASK-15942.5](../tasks/task-15942.5%20-%20Bound-matrix-and-role-comparison-reads-and-preserve-unknown-grant-state.md) |
| Invitations, rejected organization read | The elevated-label JWT visit recorded 67 HTTP 403 responses from `/admin/orgs` among 69 proxy responses. Each standard fixture recorded four proxy responses total. `loadOrgs` depends on the toast context and a rejection posts a toast, which reruns the effect. [TASK-15942.85](../tasks/task-15942.85%20-%20Stop-Invitations-from-repeatedly-fetching-a-rejected-organization-directory.md) |
| Resource Governor, load or refresh | Mocked component with 1,000 users and 10,000 usage rows made 10 user-page reads, 1,000 membership reads and 20 usage reads. These 1,030 calls exclude policy/events panels. [TASK-15942.31](../tasks/task-15942.31%20-%20Bound-Resource-Governor-scope-and-usage-requests-on-load-and-refresh.md) |
| Jobs domain filter | Five simulated edits plus Apply triggered 36 reads across six methods after initial load. A list restricted to 100 recent jobs also supplies the displayed 24-hour throughput. [TASK-15942.47](../tasks/task-15942.47%20-%20Issue-Jobs-filter-queries-once-and-ignore-superseded-responses.md) · [TASK-15942.45](../tasks/task-15942.45%20-%20Calculate-24-hour-Jobs-throughput-from-the-intended-population.md) |
| API-key inventory / BYOK usage | Source-derived, at 1,000 users the key hub issues 10 user pages + 1,000 key lists + one usage lookup. BYOK usage can add 10 raw usage pages to 10 user pages and 1,000 key lookups. Group/filter at the server with authoritative totals and explicit coverage. [TASK-15942.10](../tasks/task-15942.10%20-%20Page-or-batch-the-standalone-API-key-inventory-on-the-server.md) · [TASK-15942.55](../tasks/task-15942.55%20-%20Replace-the-BYOK-usage-page-s-per-user-request-burst-and-sampled-attribution.md) |
| Monitoring, mount and Pause | Two initial history calls and one more five minutes after Pause were measured with controlled timers. Primary metrics issued zero additional reads in the same interval. [TASK-15942.37](../tasks/task-15942.37%20-%20Make-monitoring-history-respect-pause-visibility-and-the-selected-range.md) |
| Exports and correlation | A 52-match synthetic log search stopped at 25 results. The Data Ops export has a source-derived 10,000-row bound and buffers the downloaded Blob. Heap and production latency were not measured. [TASK-15942.29](../tasks/task-15942.29%20-%20Search-correlated-and-regex-system-logs-before-paginating.md) · [TASK-15942.49](../tasks/task-15942.49%20-%20Make-data-ops-exports-complete-or-explicitly-bounded-and-avoid-buffering-the-download.md) |

## Shared code and operator controls

- Directory and pagination. `lib/normalize.ts` and the organizations page already accept the paged envelope. Reuse the typed adapter across the seven array-only callers. Keep server totals all the way to pagination. [TASK-15942.1](../tasks/task-15942.1%20-%20Restore-server-pagination-and-filters-on-the-standalone-Users-directory.md) · [TASK-15942.2](../tasks/task-15942.2%20-%20Read-the-paginated-organization-directory-across-the-standalone-admin-UI.md).
- Load lifetimes. `usePagedResource` is already used on backups and incidents, and `useResourceState` on Users. Both permit stale completions today. Repair their request ownership before moving local dashboard/audit loaders to shared code. Keep abort propagation, visible loading, errors and totals independent for each active scope. [TASK-15942.72](../tasks/task-15942.72%20-%20Protect-shared-resource-hooks-from-superseded-loads-and-manual-reloads.md) · [TASK-15942.25](../tasks/task-15942.25%20-%20Keep-the-dashboard-scoped-to-the-current-organization-while-requests-are-pending.md) · [TASK-15942.28](../tasks/task-15942.28%20-%20Discard-late-audit-page-responses-after-organization-and-filter-changes.md).
- Permissions, dialogs and storage. `PermissionGuard` retains role-derived visibility when effective permission loading fails. Both authorized admin fixtures saw the Registration page’s access-denied message with zero failed proxy reads. Its `read:users` page guard diverges from the mounted admin registration contract. Scope identity requests to the current session. Reuse the existing mode-aware privileged dialog only when the server consumes the corresponding reason and reauthentication. Preserve ordinary confirmation where applicable. [TASK-15942.73](../tasks/task-15942.73%20-%20Invalidate-pending-identity-and-organization-reads-when-the-admin-session-changes.md) · [TASK-15942.83](../tasks/task-15942.83%20-%20Match-standalone-admin-navigation-to-server-authorized-capabilities.md) · [TASK-15942.63](../tasks/task-15942.63%20-%20Make-BYOK-shared-key-confirmation-match-the-server-s-reauthentication-and-audit-contract.md) · [TASK-15942.24](../tasks/task-15942.24%20-%20Isolate-saved-admin-views-and-organization-preferences-between-operator-sessions.md).
- Keyboard and narrow layouts. At 390 px the matrix cell toggled with Space and the lower search failed to change its rows. Escape cancelled a password reset without a write but left focus on BODY. The responsive drawer already captures and restores its opener. [TASK-15942.7](../tasks/task-15942.7%20-%20Make-all-visible-permission-matrix-filters-and-group-controls-operable.md) · [TASK-15942.74](../tasks/task-15942.74%20-%20Restore-keyboard-focus-after-cancelling-an-operator-confirmation.md).
- Formatting and exports. The shared health normalizer and Blob URL handoff already exist. Reuse them for the matching dependency and export code. Preserve billing-specific date/currency and server filename rules. [TASK-15942.41](../tasks/task-15942.41%20-%20Use-the-shared-health-vocabulary-for-dependency-failures.md) · [TASK-15942.78](../tasks/task-15942.78%20-%20Reuse-the-shared-Blob-download-helper-across-exports.md).

## Prior reviews rechecked

The March admin-ui review was used for leads. The dashboard now polls while visible, its storage bar has progress semantics, monitoring offers Pause, and incidents support notification and SLA state. The current defects concern the separate metrics timer and per-recipient results. Plan deletion now tries to check impact, but its subscription lookup uses a retired contract. The audit-to-logs link exists, while request identity and server-side correlation remain incomplete. See [TASK-15942.37](../tasks/task-15942.37%20-%20Make-monitoring-history-respect-pause-visibility-and-the-selected-range.md) · [TASK-15942.40](../tasks/task-15942.40%20-%20Report-incident-stakeholder-notification-outcomes-per-recipient.md) · [TASK-15942.53](../tasks/task-15942.53%20-%20Read-standalone-subscriptions-through-the-mounted-paginated-admin-contract.md) · [TASK-15942.29](../tasks/task-15942.29%20-%20Search-correlated-and-regex-system-logs-before-paginating.md).

The earlier TASK-15941 audit covers the end-user WebUI. Its permission-matrix, override, billing and native Server Admin tasks were compared only at shared contracts and operator handoffs. TASK-15699 already covers the missing standalone unlock workflow. Completed historical fixes for subscription-schema availability and backend daily usage do not cover the standalone revenue or fan-out issues.

## Finding index

Each task records the affected operator, source contract, correction and measurable acceptance criteria. Each ID links to its Backlog record.

### Identity and organizations

| Task | Priority | Fix |
| --- | --- | --- |
| [TASK-15942.1](../tasks/task-15942.1%20-%20Restore-server-pagination-and-filters-on-the-standalone-Users-directory.md) | High | Restore server pagination and filters on the standalone Users directory |
| [TASK-15942.2](../tasks/task-15942.2%20-%20Read-the-paginated-organization-directory-across-the-standalone-admin-UI.md) | High | Read the paginated organization directory across the standalone admin UI |
| [TASK-15942.3](../tasks/task-15942.3%20-%20Use-server-scope-when-opening-user-management-and-security-controls.md) | High | Use server scope when opening user management and security controls |
| [TASK-15942.4](../tasks/task-15942.4%20-%20Restore-role-detail-editing-and-assigned-user-contracts-in-standalone-RBAC.md) | High | Restore role detail, editing and assigned-user contracts in standalone RBAC |
| [TASK-15942.5](../tasks/task-15942.5%20-%20Bound-matrix-and-role-comparison-reads-and-preserve-unknown-grant-state.md) | Medium | Bound matrix and role-comparison reads and preserve unknown grant state |
| [TASK-15942.6](../tasks/task-15942.6%20-%20Reconcile-each-permission-matrix-change-after-a-partial-save.md) | High | Reconcile each permission-matrix change after a partial save |
| [TASK-15942.7](../tasks/task-15942.7%20-%20Make-all-visible-permission-matrix-filters-and-group-controls-operable.md) | Medium | Make all visible permission-matrix filters and group controls operable |
| [TASK-15942.8](../tasks/task-15942.8%20-%20Identify-failed-users-and-retry-only-outstanding-privileged-bulk-actions.md) | High | Identify failed users and retry only outstanding privileged bulk actions |
| [TASK-15942.9](../tasks/task-15942.9%20-%20Restore-usable-API-key-rotation-in-single-user-detail-and-bulk-workflows.md) | High | Restore usable API-key rotation in single-user detail and bulk workflows |
| [TASK-15942.10](../tasks/task-15942.10%20-%20Page-or-batch-the-standalone-API-key-inventory-on-the-server.md) | Medium | Page or batch the standalone API-key inventory on the server |
| [TASK-15942.11](../tasks/task-15942.11%20-%20Read-API-key-usage-within-the-backend-limit-and-distinguish-unavailable-attribution.md) | Medium | Read API-key usage within the backend limit and distinguish unavailable attribution |
| [TASK-15942.12](../tasks/task-15942.12%20-%20Create-and-reissue-organization-invites-through-the-supported-invitation-contract.md) | High | Create and reissue organization invites through the supported invitation contract |
| [TASK-15942.13](../tasks/task-15942.13%20-%20Keep-invitation-rows-status-and-actions-bound-to-the-selected-organization.md) | Medium | Keep invitation rows, status and actions bound to the selected organization |
| [TASK-15942.85](../tasks/task-15942.85%20-%20Stop-Invitations-from-repeatedly-fetching-a-rejected-organization-directory.md) | High | Stop Invitations from repeatedly fetching a rejected organization directory |
| [TASK-15942.14](../tasks/task-15942.14%20-%20Distinguish-incomplete-key-and-MFA-evidence-in-the-security-risk-breakdown.md) | Medium | Distinguish incomplete key and MFA evidence in the security risk breakdown |
| [TASK-15942.15](../tasks/task-15942.15%20-%20Use-one-truthful-organization-delete-confirmation-across-list-and-detail.md) | High | Use one truthful organization-delete confirmation across list and detail |
| [TASK-15942.16](../tasks/task-15942.16%20-%20Clear-previous-organization-details-and-disable-writes-when-a-section-fails-to-load.md) | High | Clear previous organization details and disable writes when a section fails to load |
| [TASK-15942.17](../tasks/task-15942.17%20-%20Reuse-the-working-shared-provider-key-contract-in-organization-and-provider-details.md) | High | Reuse the working shared-provider-key contract in organization and provider details |
| [TASK-15942.18](../tasks/task-15942.18%20-%20Read-and-write-the-documented-grant-and-deny-effects-on-user-overrides.md) | High | Read and write the documented grant and deny effects on user overrides |
| [TASK-15942.19](../tasks/task-15942.19%20-%20Restore-per-user-rate-limit-reads-without-erasing-independently-loaded-permissions.md) | High | Restore per-user rate-limit reads without erasing independently loaded permissions |
| [TASK-15942.20](../tasks/task-15942.20%20-%20Bind-API-key-rows-selections-and-one-time-displays-to-the-current-subject.md) | High | Bind API-key rows, selections and one-time displays to the current subject |
| [TASK-15942.21](../tasks/task-15942.21%20-%20Represent-suspended-API-keys-in-key-tables-and-security-counts.md) | Medium | Represent suspended API keys in key tables and security counts |
| [TASK-15942.22](../tasks/task-15942.22%20-%20Make-All-Organizations-team-browsing-and-bulk-controls-reflect-their-actual-scope.md) | Medium | Make All Organizations team browsing and bulk controls reflect their actual scope |
| [TASK-15942.23](../tasks/task-15942.23%20-%20Align-the-general-permission-delete-control-with-supported-RBAC-operations.md) | Medium | Align the general permission delete control with supported RBAC operations |
| [TASK-15942.24](../tasks/task-15942.24%20-%20Isolate-saved-admin-views-and-organization-preferences-between-operator-sessions.md) | Medium | Isolate saved admin views and organization preferences between operator sessions |
| [TASK-15699](../tasks/task-15699%20-%20Show-and-undo-the-account-lock-in-admin-ui.md) | High | Show and undo the account lock in admin-ui |

### Jobs, operational data and monitoring

| Task | Priority | Fix |
| --- | --- | --- |
| [TASK-15942.25](../tasks/task-15942.25%20-%20Keep-the-dashboard-scoped-to-the-current-organization-while-requests-are-pending.md) | High | Keep the dashboard scoped to the current organization while requests are pending |
| [TASK-15942.26](../tasks/task-15942.26%20-%20Apply-audit-event-filters-consistently-to-pages-and-saved-pattern-alerts.md) | High | Apply audit event filters consistently to pages and saved-pattern alerts |
| [TASK-15942.27](../tasks/task-15942.27%20-%20Generate-bounded-audit-compliance-reports-within-the-FastAPI-page-limit.md) | High | Generate bounded audit compliance reports within the FastAPI page limit |
| [TASK-15942.28](../tasks/task-15942.28%20-%20Discard-late-audit-page-responses-after-organization-and-filter-changes.md) | High | Discard late audit page responses after organization and filter changes |
| [TASK-15942.29](../tasks/task-15942.29%20-%20Search-correlated-and-regex-system-logs-before-paginating.md) | High | Search correlated and regex system logs before paginating |
| [TASK-15942.30](../tasks/task-15942.30%20-%20Use-the-Resource-Governor-policy-list-and-versioned-write-contracts.md) | High | Use the Resource Governor policy list and versioned write contracts |
| [TASK-15942.31](../tasks/task-15942.31%20-%20Bound-Resource-Governor-scope-and-usage-requests-on-load-and-refresh.md) | Medium | Bound Resource Governor scope and usage requests on load and refresh |
| [TASK-15942.32](../tasks/task-15942.32%20-%20Respect-confirmation-and-mutation-results-when-operating-on-one-job.md) | High | Respect confirmation and mutation results when operating on one job |
| [TASK-15942.33](../tasks/task-15942.33%20-%20Bind-data-erasure-request-confirmation-to-the-reviewed-subject.md) | High | Bind data erasure request confirmation to the reviewed subject |
| [TASK-15942.34](../tasks/task-15942.34%20-%20Select-and-confirm-the-Kanban-user-before-running-index-maintenance.md) | Medium | Select and confirm the Kanban user before running index maintenance |
| [TASK-15942.35](../tasks/task-15942.35%20-%20Show-backup-history-according-to-the-evidence-available-for-each-snapshot.md) | Medium | Show backup history according to the evidence available for each snapshot |
| [TASK-15942.36](../tasks/task-15942.36%20-%20Reach-all-backup-schedules-and-eligible-target-users.md) | Medium | Reach all backup schedules and eligible target users |
| [TASK-15942.37](../tasks/task-15942.37%20-%20Make-monitoring-history-respect-pause-visibility-and-the-selected-range.md) | Medium | Make monitoring history respect pause, visibility and the selected range |
| [TASK-15942.38](../tasks/task-15942.38%20-%20Deliver-enabled-compliance-report-schedules-and-distinguish-successful-sends.md) | High | Deliver enabled compliance report schedules and distinguish successful sends |
| [TASK-15942.39](../tasks/task-15942.39%20-%20Distinguish-unavailable-compliance-posture-inputs-from-measured-zero.md) | Medium | Distinguish unavailable compliance posture inputs from measured zero |
| [TASK-15942.40](../tasks/task-15942.40%20-%20Report-incident-stakeholder-notification-outcomes-per-recipient.md) | High | Report incident stakeholder notification outcomes per recipient |
| [TASK-15942.41](../tasks/task-15942.41%20-%20Use-the-shared-health-vocabulary-for-dependency-failures.md) | Medium | Use the shared health vocabulary for dependency failures |
| [TASK-15942.42](../tasks/task-15942.42%20-%20Use-one-contract-backed-permission-and-token-diagnostic-per-operation.md) | Medium | Use one contract-backed permission and token diagnostic per operation |
| [TASK-15942.43](../tasks/task-15942.43%20-%20Keep-debug-key-lookup-and-budget-targets-distinct-from-the-operator-credential.md) | Medium | Keep debug key lookup and budget targets distinct from the operator credential |
| [TASK-15942.44](../tasks/task-15942.44%20-%20Label-dashboard-queue-counts-using-Jobs-status-semantics.md) | Medium | Label dashboard queue counts using Jobs status semantics |
| [TASK-15942.45](../tasks/task-15942.45%20-%20Calculate-24-hour-Jobs-throughput-from-the-intended-population.md) | Medium | Calculate 24-hour Jobs throughput from the intended population |
| [TASK-15942.46](../tasks/task-15942.46%20-%20Keep-Jobs-panel-failures-distinct-from-empty-queues.md) | Medium | Keep Jobs panel failures distinct from empty queues |
| [TASK-15942.47](../tasks/task-15942.47%20-%20Issue-Jobs-filter-queries-once-and-ignore-superseded-responses.md) | Medium | Issue Jobs filter queries once and ignore superseded responses |
| [TASK-15942.48](../tasks/task-15942.48%20-%20Route-Jobs-SLA-management-and-attachment-reads-through-the-registered-Jobs-router.md) | High | Route Jobs SLA management and attachment reads through the registered Jobs router |
| [TASK-15942.49](../tasks/task-15942.49%20-%20Make-data-ops-exports-complete-or-explicitly-bounded-and-avoid-buffering-the-download.md) | Medium | Make data-ops exports complete or explicitly bounded and avoid buffering the download |

### Services, billing and integrations

| Task | Priority | Fix |
| --- | --- | --- |
| [TASK-15942.50](../tasks/task-15942.50%20-%20Preserve-scope-and-budgets-when-editing-ACP-agent-configurations-and-permission-policies.md) | High | Preserve scope and budgets when editing ACP agent configurations and permission policies |
| [TASK-15942.51](../tasks/task-15942.51%20-%20Persist-and-remove-per-provider-organization-budgets-from-the-standalone-editor.md) | High | Persist and remove per-provider organization budgets from the standalone editor |
| [TASK-15942.52](../tasks/task-15942.52%20-%20Distinguish-unavailable-revenue-analytics-from-measured-zero-revenue.md) | High | Distinguish unavailable revenue analytics from measured zero revenue |
| [TASK-15942.53](../tasks/task-15942.53%20-%20Read-standalone-subscriptions-through-the-mounted-paginated-admin-contract.md) | High | Read standalone subscriptions through the mounted paginated admin contract |
| [TASK-15942.54](../tasks/task-15942.54%20-%20Apply-the-active-organization-throughout-standalone-router-usage-analytics.md) | High | Apply the active organization throughout standalone router usage analytics |
| [TASK-15942.55](../tasks/task-15942.55%20-%20Replace-the-BYOK-usage-page-s-per-user-request-burst-and-sampled-attribution.md) | Medium | Replace the BYOK usage page's per-user request burst and sampled attribution |
| [TASK-15942.56](../tasks/task-15942.56%20-%20Keep-BYOK-organization-views-and-global-credential-source-counters-truthful.md) | High | Keep BYOK organization views and global credential-source counters truthful |
| [TASK-15942.57](../tasks/task-15942.57%20-%20Resolve-ACP-session-owners-with-the-supported-directory-contract.md) | Medium | Resolve ACP session owners with the supported directory contract |
| [TASK-15942.58](../tasks/task-15942.58%20-%20Make-all-ACP-session-pages-reachable-and-state-the-export-scope.md) | Medium | Make all ACP session pages reachable and state the export scope |
| [TASK-15942.59](../tasks/task-15942.59%20-%20Show-the-configured-provider-inventory-on-AI-Overview.md) | Medium | Show the configured provider inventory on AI Overview |
| [TASK-15942.60](../tasks/task-15942.60%20-%20Compute-and-rank-actual-seven-day-ACP-agent-costs.md) | High | Compute and rank actual seven-day ACP agent costs |
| [TASK-15942.61](../tasks/task-15942.61%20-%20Report-a-real-daily-token-metric-in-AI-Operations-without-redundant-all-history-scans.md) | Medium | Report a real daily token metric in AI Operations without redundant all-history scans |
| [TASK-15942.62](../tasks/task-15942.62%20-%20Render-the-MCP-module-health-map-and-preserve-source-specific-errors.md) | High | Render the MCP module health map and preserve source-specific errors |
| [TASK-15942.63](../tasks/task-15942.63%20-%20Make-BYOK-shared-key-confirmation-match-the-server-s-reauthentication-and-audit-contract.md) | High | Make BYOK shared-key confirmation match the server's reauthentication and audit contract |
| [TASK-15942.64](../tasks/task-15942.64%20-%20Continue-tracking-a-BYOK-validation-job-after-a-transient-status-read-failure.md) | Medium | Continue tracking a BYOK validation job after a transient status-read failure |
| [TASK-15942.65](../tasks/task-15942.65%20-%20Honor-the-voice-command-action-type-filter-without-reloading-the-full-catalog-and-analytics.md) | Medium | Honor the voice command action-type filter without reloading the full catalog and analytics |
| [TASK-15942.66](../tasks/task-15942.66%20-%20Make-built-in-voice-commands-read-only-on-the-standalone-list-and-detail-pages.md) | Medium | Make built-in voice commands read-only on the standalone list and detail pages |
| [TASK-15942.67](../tasks/task-15942.67%20-%20Bind-a-draft-shared-credential-to-the-organization-where-the-form-was-opened.md) | High | Bind a draft shared credential to the organization where the form was opened |
| [TASK-15942.68](../tasks/task-15942.68%20-%20Persist-standalone-ACP-agent-configurations-across-workers-and-restarts.md) | High | Persist standalone ACP agent configurations across workers and restarts |
| [TASK-15942.69](../tasks/task-15942.69%20-%20Carry-the-operator-s-reason-into-maintenance-and-feature-flag-deletion-audits.md) | Medium | Carry the operator's reason into maintenance and feature-flag deletion audits |
| [TASK-15942.70](../tasks/task-15942.70%20-%20Gate-hosted-only-standalone-billing-controls-on-the-deployed-backend-capability.md) | Medium | Gate hosted-only standalone billing controls on the deployed backend capability |
| [TASK-15942.71](../tasks/task-15942.71%20-%20Prevent-a-late-organization-budget-read-from-replacing-the-current-organization-s-results.md) | Medium | Prevent a late organization budget read from replacing the current organization's results |

### Shared UI, runtime contracts and test coverage

| Task | Priority | Fix |
| --- | --- | --- |
| [TASK-15942.72](../tasks/task-15942.72%20-%20Protect-shared-resource-hooks-from-superseded-loads-and-manual-reloads.md) | High | Protect shared resource hooks from superseded loads and manual reloads |
| [TASK-15942.73](../tasks/task-15942.73%20-%20Invalidate-pending-identity-and-organization-reads-when-the-admin-session-changes.md) | High | Invalidate pending identity and organization reads when the admin session changes |
| [TASK-15942.74](../tasks/task-15942.74%20-%20Restore-keyboard-focus-after-cancelling-an-operator-confirmation.md) | Medium | Restore keyboard focus after cancelling an operator confirmation |
| [TASK-15942.75](../tasks/task-15942.75%20-%20Ship-the-icons-referenced-by-the-standalone-admin-manifest.md) | Low | Ship the icons referenced by the standalone admin manifest |
| [TASK-15942.76](../tasks/task-15942.76%20-%20Avoid-a-dead-Billing-link-in-standalone-admin-breadcrumbs.md) | Low | Avoid a dead Billing link in standalone admin breadcrumbs |
| [TASK-15942.77](../tasks/task-15942.77%20-%20Remove-duplicate-destinations-from-the-standalone-admin-navigation.md) | Low | Remove duplicate destinations from the standalone admin navigation |
| [TASK-15942.78](../tasks/task-15942.78%20-%20Reuse-the-shared-Blob-download-helper-across-exports.md) | Low | Reuse the shared Blob download helper across exports |
| [TASK-15942.79](../tasks/task-15942.79%20-%20Distinguish-never-signed-in-from-dormant-in-the-admin-Users-table.md) | Medium | Distinguish never signed in from dormant in the admin Users table |
| [TASK-15942.80](../tasks/task-15942.80%20-%20Serve-the-historical-series-requested-by-Monitoring-and-Jobs.md) | High | Serve the historical series requested by Monitoring and Jobs |
| [TASK-15942.81](../tasks/task-15942.81%20-%20Keep-one-unavailable-embeddings-check-from-blanking-the-Dependencies-screen.md) | High | Keep one unavailable embeddings check from blanking the Dependencies screen |
| [TASK-15942.82](../tasks/task-15942.82%20-%20Avoid-the-guaranteed-missing-event-stream-read-on-Resource-Governor-refresh.md) | Medium | Avoid the guaranteed missing event-stream read on Resource Governor refresh |
| [TASK-15942.83](../tasks/task-15942.83%20-%20Match-standalone-admin-navigation-to-server-authorized-capabilities.md) | High | Match standalone admin navigation to server-authorized capabilities |
| [TASK-15942.84](../tasks/task-15942.84%20-%20Restore-confirmation-provider-coverage-for-three-standalone-admin-test-suites.md) | Medium | Restore confirmation-provider coverage for three standalone admin test suites |
