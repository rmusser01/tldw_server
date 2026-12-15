---
id: DOC-12
title: Standalone admin WebUI production manifest at bed3886c
---

Pinned source `bed3886c14f123f6ce5b30ef760b64337e71225e`. Paths below are relative to the repository-root `admin-ui/`. A Git tree listing of that directory contains **445 tracked files**. **233** entries supply the shipped app or its runtime/build configuration. Production files were inventoried by path. Page and feature workflows were traced to their contracts. The coverage report and browser ledger give the depth of verification for each route. A primitive, type or lockfile has no independent operator transaction.

| Classification | Files |
| --- | ---: |
| Development tooling | 3 |
| Runtime and build configuration | 13 |
| Documentation and licensing | 22 |
| Test, fixture or test runner | 187 |
| Page entry points | 46 |
| HTTP handlers | 7 |
| App shell and feature support | 53 |
| Shared and domain components | 31 |
| Shared UI primitives | 25 |
| Client libraries, state and services | 54 |
| Shared types | 4 |

The test inventory includes co-located Vitest files, snapshots, runner configuration and Playwright support. Release notes, historic audit/design documents and licensing inform the review. The development container, lint configuration and Git ignore file are development tooling.

## Page entry points

- `app/acp-agents/page.tsx`
- `app/acp-sessions/page.tsx`
- `app/ai-ops/page.tsx`
- `app/ai-overview/page.tsx`
- `app/api-keys/page.tsx`
- `app/audit/page.tsx`
- `app/billing/analytics/page.tsx`
- `app/budgets/page.tsx`
- `app/byok/page.tsx`
- `app/compliance/page.tsx`
- `app/config/page.tsx`
- `app/data-ops/page.tsx`
- `app/debug/page.tsx`
- `app/dependencies/page.tsx`
- `app/feature-registry/page.tsx`
- `app/flags/page.tsx`
- `app/incidents/page.tsx`
- `app/invitations/page.tsx`
- `app/jobs/page.tsx`
- `app/login/page.tsx`
- `app/logs/page.tsx`
- `app/mcp-servers/page.tsx`
- `app/monitoring/page.tsx`
- `app/onboarding/page.tsx`
- `app/organizations/[id]/page.tsx`
- `app/organizations/page.tsx`
- `app/page.tsx`
- `app/plans/page.tsx`
- `app/providers/page.tsx`
- `app/resource-governor/page.tsx`
- `app/roles/[id]/page.tsx`
- `app/roles/compare/page.tsx`
- `app/roles/matrix/page.tsx`
- `app/roles/page.tsx`
- `app/security/page.tsx`
- `app/subscriptions/page.tsx`
- `app/teams/[id]/page.tsx`
- `app/teams/page.tsx`
- `app/usage/page.tsx`
- `app/users/[id]/api-keys/page.tsx`
- `app/users/[id]/page.tsx`
- `app/users/page.tsx`
- `app/users/registration/page.tsx`
- `app/voice-commands/[id]/page.tsx`
- `app/voice-commands/page.tsx`
- `app/webhooks/page.tsx`

## HTTP handlers

- `app/api/auth/apikey/route.ts`
- `app/api/auth/login/route.ts`
- `app/api/auth/logout/route.ts`
- `app/api/auth/mfa/login/route.ts`
- `app/api/health/ready/route.ts`
- `app/api/health/route.ts`
- `app/api/proxy/[...path]/route.ts`

## App shell and feature support

- `app/error.tsx`
- `app/global-error.tsx`
- `app/globals.css`
- `app/layout.tsx`
- `app/manifest.ts`
- `app/monitoring/alert-state-utils.ts`
- `app/monitoring/components/AlertRulesPanel.tsx`
- `app/monitoring/components/AlertsPanel.tsx`
- `app/monitoring/components/ErrorBreakdownPanel.tsx`
- `app/monitoring/components/MetricsChart.tsx`
- `app/monitoring/components/MetricsGrid.tsx`
- `app/monitoring/components/MonitoringFeedbackBanners.tsx`
- `app/monitoring/components/MonitoringManagementPanels.tsx`
- `app/monitoring/components/MonitoringMetricsSection.tsx`
- `app/monitoring/components/MonitoringPageHeader.tsx`
- `app/monitoring/components/NotificationsPanel.tsx`
- `app/monitoring/components/SystemStatusPanel.tsx`
- `app/monitoring/components/TimeRangeControls.tsx`
- `app/monitoring/components/WatchlistsPanel.tsx`
- `app/monitoring/load-state-utils.ts`
- `app/monitoring/metrics-state-utils.ts`
- `app/monitoring/notification-utils.ts`
- `app/monitoring/status-utils.ts`
- `app/monitoring/types.ts`
- `app/monitoring/use-alert-actions.ts`
- `app/monitoring/use-alert-rules.ts`
- `app/monitoring/use-monitoring-alert-state.ts`
- `app/monitoring/use-monitoring-dashboard-state.ts`
- `app/monitoring/use-monitoring-data-loader.ts`
- `app/monitoring/use-monitoring-management-panels-props.ts`
- `app/monitoring/use-monitoring-messages.ts`
- `app/monitoring/use-monitoring-metrics-history.ts`
- `app/monitoring/use-monitoring-metrics-section-props.ts`
- `app/monitoring/use-monitoring-notification-state.ts`
- `app/monitoring/use-monitoring-page-controller.ts`
- `app/monitoring/use-notification-actions.ts`
- `app/monitoring/use-watchlist-actions.ts`
- `app/providers.tsx`
- `app/users/[id]/components/UserMembershipDialogs.tsx`
- `app/users/[id]/components/UserProfileCard.tsx`
- `app/users/[id]/components/UserSecurityCard.tsx`
- `app/users/[id]/hooks/use-user-security.ts`
- `app/users/components/UserBulkActions.tsx`
- `app/users/hooks/use-user-filters.ts`
- `app/voice-commands/components/ActiveSessionsPanel.tsx`
- `app/voice-commands/components/TopCommandsChart.tsx`
- `app/voice-commands/components/UsageTrendsChart.tsx`
- `app/voice-commands/components/index.ts`
- `app/webhooks/use-webhook-control-plane.ts`
- `app/webhooks/use-webhook-secret-commands.ts`
- `app/webhooks/use-webhooks-page-controller.ts`
- `app/webhooks/webhook-controller-shared.ts`
- `app/webhooks/webhook-url.ts`

## Shared and domain components

- `components/Breadcrumbs.tsx`
- `components/ErrorBoundary.tsx`
- `components/InvoiceTable.tsx`
- `components/KeyboardShortcuts.tsx`
- `components/OrgContextSwitcher.tsx`
- `components/PermissionGuard.tsx`
- `components/PlanBadge.tsx`
- `components/PlanGuard.tsx`
- `components/ResponsiveLayout.tsx`
- `components/ThemeToggle.tsx`
- `components/UpgradePrompt.tsx`
- `components/UsageMeter.tsx`
- `components/api-keys/UnifiedApiKeysTable.tsx`
- `components/dashboard/ActivitySection.tsx`
- `components/dashboard/AlertsBanner.tsx`
- `components/dashboard/CreateOrganizationDialog.tsx`
- `components/dashboard/CreateRegistrationCodeDialog.tsx`
- `components/dashboard/CreateUserDialog.tsx`
- `components/dashboard/DashboardHeader.tsx`
- `components/dashboard/QuickActionsCard.tsx`
- `components/dashboard/RecentActivityCard.tsx`
- `components/dashboard/StatsGrid.tsx`
- `components/data-ops/BackupsSection.tsx`
- `components/data-ops/DataSubjectRequestsSection.tsx`
- `components/data-ops/ExportsSection.tsx`
- `components/data-ops/Field.tsx`
- `components/data-ops/MaintenanceSection.tsx`
- `components/data-ops/RetentionPoliciesSection.tsx`
- `components/users/ApiKeyCreateForm.tsx`
- `components/users/ApiKeysTable.tsx`
- `components/users/UserPicker.tsx`

## Shared UI primitives

- `components/ui/accessible-icon-button.tsx`
- `components/ui/alert.tsx`
- `components/ui/badge.tsx`
- `components/ui/button.tsx`
- `components/ui/card.tsx`
- `components/ui/checkbox.tsx`
- `components/ui/confirm-dialog.tsx`
- `components/ui/dialog.tsx`
- `components/ui/dropdown-menu.tsx`
- `components/ui/empty-state.tsx`
- `components/ui/export-menu.tsx`
- `components/ui/form.tsx`
- `components/ui/input.tsx`
- `components/ui/label.tsx`
- `components/ui/live-region.tsx`
- `components/ui/pagination.tsx`
- `components/ui/privileged-action-dialog.tsx`
- `components/ui/select.tsx`
- `components/ui/skeleton.tsx`
- `components/ui/status-indicator.tsx`
- `components/ui/table.tsx`
- `components/ui/tabs.tsx`
- `components/ui/tag-input.tsx`
- `components/ui/toast.tsx`
- `components/ui/toggle-badge-group.tsx`

## Client libraries, state and services

- `lib/admin-events.ts`
- `lib/admin-ui-flags.ts`
- `lib/api-client.ts`
- `lib/api-config.ts`
- `lib/api-keys-hub.ts`
- `lib/auth-navigation.ts`
- `lib/auth.ts`
- `lib/billing.ts`
- `lib/correlation-id.ts`
- `lib/dashboard-activity.ts`
- `lib/dashboard-health.ts`
- `lib/dashboard-kpis.ts`
- `lib/dashboard-uptime.ts`
- `lib/dashboard.ts`
- `lib/deprecated-models.ts`
- `lib/env.ts`
- `lib/export-download.ts`
- `lib/export.ts`
- `lib/format.ts`
- `lib/formatters.ts`
- `lib/http.ts`
- `lib/idempotent-command.ts`
- `lib/incident-workflow.ts`
- `lib/logger.ts`
- `lib/monitoring-alerts.ts`
- `lib/monitoring-health.ts`
- `lib/monitoring-metrics.ts`
- `lib/navigation.ts`
- `lib/normalize.ts`
- `lib/number.ts`
- `lib/permissions.ts`
- `lib/provider-models.ts`
- `lib/provider-token-trends.ts`
- `lib/rate-limit-events.ts`
- `lib/rate-limiter.ts`
- `lib/rate-limits.ts`
- `lib/role-comparison.ts`
- `lib/roles.ts`
- `lib/router-analytics-client.ts`
- `lib/router-analytics-types.ts`
- `lib/scoped-storage.ts`
- `lib/security-health.ts`
- `lib/server-auth.ts`
- `lib/type-guards.ts`
- `lib/usage-forecast.ts`
- `lib/usage-insights.ts`
- `lib/use-keyboard-shortcuts.ts`
- `lib/use-paged-resource.ts`
- `lib/use-resource-state.ts`
- `lib/use-url-state.ts`
- `lib/use-user-api-keys.ts`
- `lib/utils.ts`
- `lib/validations.ts`
- `lib/voice-commands.ts`

## Shared types

- `types/email-deliveries.ts`
- `types/incidents.ts`
- `types/index.ts`
- `types/webhooks.ts`

## Runtime and build configuration

- `.env.example`
- `bun.lock`
- `instrumentation.ts`
- `middleware.ts`
- `next-env.d.ts`
- `next.config.mjs`
- `package.json`
- `postcss.config.js`
- `sentry.client.config.ts`
- `sentry.edge.config.ts`
- `sentry.server.config.ts`
- `tailwind.config.ts`
- `tsconfig.json`
