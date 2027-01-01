import { useQuery } from "@tanstack/react-query"
import { deriveConnectionAuthorityId } from "@/services/chat-surface-scope"
import { tldwClient, type TldwConfig } from "./TldwApiClient"

/**
 * Query keys + thin hooks for admin reference data (admin perf B-S4 / F11).
 *
 * Reference data (system stats, users pages, roles, permissions) is fetched
 * once per staleTime window no matter how many admin surfaces mount: every
 * hook and the module-signal probes share these keys and the admin
 * QueryClient provided by `AdminQueryProvider` (mounted by AdminRouteShell).
 *
 * Mutations elsewhere must invalidate via
 * `queryClient.invalidateQueries({ queryKey: adminKeys... })` after edits so
 * every mounted consumer refetches.
 */
export const adminKeys = {
  /** Prefix covering every admin query (used to drop the cache when the
   *  connection target changes). */
  all: ["admin"] as const,
  systemStats: ["admin", "system-stats"] as const,
  usersPage: (page: number, limit: number, search?: string) =>
    ["admin", "users", page, limit, search ?? ""] as const,
  usersForConnection: (config: TldwConfig) =>
    ["admin", "users", deriveConnectionAuthorityId(config)] as const,
  roles: ["admin", "roles"] as const,
  permissions: ["admin", "permissions"] as const,
  // Module-signal probes (admin-module-signals.ts). systemStats is shared
  // with the pages above so the overview probe and the dashboards reuse one
  // fetch; the remaining probes are overview-cheap endpoints that get the
  // same stale-window treatment.
  securityAlertStatus: ["admin", "security-alert-status"] as const,
  backups: ["admin", "backups"] as const,
  llamacppStatus: ["admin", "llamacpp-status"] as const,
  mlxStatus: ["admin", "mlx-status"] as const,
  governorCoverage: ["admin", "governor-coverage"] as const
}

export const useSystemStats = (options?: { timeoutMs?: number; configSnapshot?: TldwConfig }) =>
  useQuery({
    queryKey: options?.configSnapshot ? [...adminKeys.systemStats, deriveConnectionAuthorityId(options.configSnapshot)] : adminKeys.systemStats,
    queryFn: ({ signal }) => tldwClient.getSystemStats({ ...options, abortSignal: signal })
  })

export const useUsersPage = (
  page: number, limit: number, search?: string,
  filters?: { config: TldwConfig; role?: string; active?: boolean }
) =>
  useQuery({
    queryKey: filters
      ? [...adminKeys.usersForConnection(filters.config), page, limit, search ?? "", filters.role ?? null, filters.active ?? null]
      : adminKeys.usersPage(page, limit, search),
    queryFn: ({ signal }) => tldwClient.listAdminUsers(
      { page, limit, search, role: filters?.role, is_active: filters?.active },
      { configSnapshot: filters?.config, abortSignal: signal }
    ),
    // Revisit a Server Admin selection with fresh rows before enabling its actions.
    ...(filters ? { staleTime: 0 } : {})
  })

export const useAdminRoles = (config?: TldwConfig) =>
  useQuery({
    queryKey: config ? [...adminKeys.roles, deriveConnectionAuthorityId(config)] : adminKeys.roles,
    queryFn: ({ signal }) => tldwClient.listAdminRoles({ ...(config ? { configSnapshot: config } : {}), abortSignal: signal })
  })

export const useAdminPermissions = (config?: TldwConfig) =>
  useQuery({
    queryKey: config ? [...adminKeys.permissions, deriveConnectionAuthorityId(config)] : adminKeys.permissions,
    queryFn: ({ signal }) => tldwClient.listPermissions({ ...(config ? { configSnapshot: config } : {}), abortSignal: signal })
  })
