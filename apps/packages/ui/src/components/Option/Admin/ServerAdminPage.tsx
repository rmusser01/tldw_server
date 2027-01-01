import React from "react"
import { useQueryClient } from "@tanstack/react-query"
import {
  Typography,
  Card,
  Descriptions,
  Button,
  Space,
  Table,
  Tag,
  Select,
  Switch,
  Divider,
  Input,
  Popconfirm,
  Form,
  Modal
} from "antd"
import { useTranslation } from "react-i18next"
import {
  tldwClient,
  type TldwConfig,
  type AdminUserSummary,
  type AdminRole,
  type MediaIngestionBudgetDiagnostics
} from "@/services/tldw/TldwApiClient"
import { adminKeys, useAdminRoles, useSystemStats, useUsersPage } from "@/services/tldw/adminQueries"
import { PageShell } from "@/components/Common/PageShell"
import { isTimeoutLikeError } from "@/utils/request-timeout"
import {
  deriveAdminGuardFromError,
  sanitizeAdminErrorMessage
} from "./admin-error-utils"
import { AdminAudioInstallerCard } from "./AdminAudioInstallerCard"
import { formatAdminDateTime } from "./admin-format"
import {
  PermissionNotice,
  RecoveryCallout,
  StatePanel
} from "@/components/ui/state"
import { Alert, Badge } from "@/components/ui/primitives"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { deriveConnectionAuthorityId } from "@/services/chat-surface-scope"

const { Title, Text } = Typography
const SYSTEM_STATS_TIMEOUT_MS = 10_000
const LEGACY_STORAGE_MAX_REASONABLE_MB = 10 * 1024 * 1024
const TLDW_SERVER_DOCUMENTATION_URL =
  "https://github.com/rmusser01/tldw_server#documentation--resources"

const formatBytesForAdmin = (value: number | null | undefined): string => {
  if (typeof value !== "number" || !Number.isFinite(value)) return "–"
  if (value < 1024) return `${value} B`

  const units = ["KiB", "MiB", "GiB", "TiB"]
  let normalized = value / 1024
  let unitIndex = 0
  while (normalized >= 1024 && unitIndex < units.length - 1) {
    normalized /= 1024
    unitIndex += 1
  }
  const rounded = normalized.toFixed(1).replace(/\.0$/, "")
  return `${rounded} ${units[unitIndex]}`
}

const formatMegabytesForAdmin = (value: number | null | undefined): string => {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return "–"

  // Keep a narrow fallback for legacy backends that leaked raw bytes into *_mb fields.
  // Legitimate *_mb values can be large, so only treat values above a 10 TiB-equivalent
  // megabyte total as raw bytes. This still catches sub-1 GiB legacy byte payloads.
  const bytesValue =
    value > LEGACY_STORAGE_MAX_REASONABLE_MB ? value : value * 1024 * 1024
  return formatBytesForAdmin(bytesValue)
}

const formatRetryAfterForAdmin = (value: number | null | undefined): string => {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return "–"
  if (value < 60) {
    return `~${Math.round(value)}s`
  }
  if (value < 3600) {
    return `~${Math.round(value / 60)}m`
  }

  const totalMinutes = Math.round(value / 60)
  const hours = Math.floor(totalMinutes / 60)
  const minutes = totalMinutes % 60
  if (hours >= 24) {
    const days = Math.floor(hours / 24)
    const remainingHours = hours % 24
    if (remainingHours > 0) {
      return `~${days}d ${remainingHours}h`
    }
    return `~${days}d`
  }
  return `~${hours}h ${minutes}m`
}

export const ServerAdminPage: React.FC = () => {
  const { config, authorityLoading } = useCanonicalConnectionConfig()
  const { t } = useTranslation("settings")
  if (!config || authorityLoading) {
    return <p role="status">{t("admin.resolvingConnection", "Resolving admin connection…")}</p>
  }
  return <ServerAdminWorkspace key={deriveConnectionAuthorityId(config)} config={config} />
}

const ServerAdminWorkspace: React.FC<{ config: TldwConfig }> = ({ config }) => {
  const message = useAntdMessage()
  const { t } = useTranslation(["option", "settings"])
  // System statistics are shared admin reference data (B-S4/F11): the query
  // hook dedupes the fetch with the other admin surfaces inside the stale
  // window. The stats request keeps its dedicated timeout cap.
  const systemStatsQuery = useSystemStats({
    timeoutMs: SYSTEM_STATS_TIMEOUT_MS, configSnapshot: config
  })
  const stats = systemStatsQuery.data ?? null
  const loading = systemStatsQuery.isFetching
  const [error, setError] = React.useState<string | null>(null)
  const [adminGuard, setAdminGuard] = React.useState<"forbidden" | "notFound" | null>(null)
  const [mediaBudget, setMediaBudget] = React.useState<MediaIngestionBudgetDiagnostics | null>(null)
  const [mediaBudgetLoading, setMediaBudgetLoading] = React.useState(false)
  const [mediaBudgetError, setMediaBudgetError] = React.useState<string | null>(null)
  const [mediaBudgetUserId, setMediaBudgetUserId] = React.useState<number | null>(null)
  const [mediaBudgetPolicyId, setMediaBudgetPolicyId] = React.useState("media.default")
  // Debounce handle for the media-budget diagnostics fetch (B-S5): typing in
  // the policy input must not fire a network call per keystroke — same shape
  // as the remote-search debounce in WatchlistsOversightPage.
  const mediaBudgetTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(null)
  const [userRoleFilter, setUserRoleFilter] = React.useState<string | undefined>(undefined)
  const [userActiveFilter, setUserActiveFilter] = React.useState<string | undefined>(undefined)
  const [usersPage, setUsersPage] = React.useState(1)
  const [usersPageSize, setUsersPageSize] = React.useState(20)
  const queryClient = useQueryClient()
  const usersQuery = useUsersPage(usersPage, usersPageSize, undefined, {
    config, role: userRoleFilter,
    active: userActiveFilter === undefined ? undefined : userActiveFilter === "active"
  })
  const usersLoading = usersQuery.isFetching
  const usersData = usersLoading || usersQuery.isError ? undefined : usersQuery.data
  const usersError = !usersLoading && usersQuery.error && sanitizeAdminErrorMessage(usersQuery.error, "Failed to load users.")
  const rolesQuery = useAdminRoles(config)
  const roles = rolesQuery.data ?? []
  const rolesLoading = rolesQuery.isFetching
  const rolesError = !rolesLoading && rolesQuery.error && sanitizeAdminErrorMessage(rolesQuery.error, "Failed to load roles.")
  const loadRoles = rolesQuery.refetch
  const [updatingUserId, setUpdatingUserId] = React.useState<number | null>(null)
  const [userChange, setUserChange] = React.useState<{
    user: AdminUserSummary
    patch: { is_active: boolean } | { role: "user" | "admin" } | { security_unlock: true }
  } | null>(null)
  const [userChangeError, setUserChangeError] = React.useState<string | null>(null)
  const [userChangeForm] = Form.useForm<{ reason: string; admin_password?: string }>()
  const userChangeSubmitting = React.useRef(false)
  const userChangeRequest = React.useRef<AbortController | null>(null)
  React.useEffect(() => () => userChangeRequest.current?.abort(), [])
  const [resetPasswordResult, setResetPasswordResult] = React.useState<{
    username: string
    temporaryPassword: string
  } | null>(null)
  const [creatingRole, setCreatingRole] = React.useState(false)
  const [deletingRoleId, setDeletingRoleId] = React.useState<number | null>(null)
  const [createRoleError, setCreateRoleError] = React.useState<string | null>(null)
  const [deleteRoleError, setDeleteRoleError] = React.useState<{ id: number; message: string } | null>(null)
  const roleWriteLifetime = React.useRef<AbortController | null>(null)
  React.useEffect(() => {
    const controller = new AbortController()
    roleWriteLifetime.current = controller
    return () => controller.abort()
  }, [])
  const [roleForm] = Form.useForm()
  const [createUserForm] = Form.useForm()
  const [createUserOpen, setCreateUserOpen] = React.useState(false)
  const [creatingUser, setCreatingUser] = React.useState(false)
  const [createUserError, setCreateUserError] = React.useState<string | null>(null)
  const openAdminDocumentation = React.useCallback(() => {
    window.open(TLDW_SERVER_DOCUMENTATION_URL, "_blank", "noopener,noreferrer")
  }, [])

  const markAdminGuardFromError = React.useCallback((err: any) => {
    const guardState = deriveAdminGuardFromError(err)
    if (guardState) {
      setAdminGuard(guardState)
    }
  }, [])

  React.useEffect(() => {
    if (!usersLoading && usersQuery.error) markAdminGuardFromError(usersQuery.error)
    if (!rolesLoading && rolesQuery.error) markAdminGuardFromError(rolesQuery.error)
  }, [usersLoading, usersQuery.error, rolesLoading, rolesQuery.error, markAdminGuardFromError])

  const refreshUsersAfterWrite = async () => {
    // Even an initial read with no cached rows must yield to the completed write.
    const pages = { queryKey: adminKeys.usersForConnection(config) }
    await queryClient.cancelQueries(pages)
    await queryClient.invalidateQueries(pages)
  }

  const loadMediaBudget = React.useCallback(
    async (userId: number, policyId: string = "media.default") => {
      try {
        setMediaBudgetLoading(true)
        const data = await tldwClient.getMediaIngestionBudgetDiagnostics({
          userId,
          policyId: policyId || "media.default"
        })
        setMediaBudget(data)
        setMediaBudgetError(null)
    } catch (e: any) {
      setMediaBudgetError(
        sanitizeAdminErrorMessage(
          e,
          "Failed to load media ingestion budget diagnostics."
        )
      )
      markAdminGuardFromError(e)
    } finally {
      setMediaBudgetLoading(false)
      }
    },
    [markAdminGuardFromError]
  )

  // Query errors keep the page's guard + timeout messaging contract: 403/404
  // map to the admin guard, timeouts get their dedicated retry hint, and the
  // error clears once a fetch succeeds again.
  React.useEffect(() => {
    const err: unknown = systemStatsQuery.error
    if (!err) {
      setError(null)
      return
    }
    markAdminGuardFromError(err)
    setError(
      isTimeoutLikeError(err)
        ? (t(
            "settings:admin.systemStatsTimeout",
            "System statistics took longer than 10 seconds. Retry to try again."
          ) as string)
        : sanitizeAdminErrorMessage(
            err,
            "Failed to load system statistics."
          )
    )
  }, [systemStatsQuery.error, markAdminGuardFromError, t])


  const handleRefresh = async () => {
    await systemStatsQuery.refetch()
    if (mediaBudgetUserId !== null && !adminGuard) {
      void loadMediaBudget(mediaBudgetUserId, mediaBudgetPolicyId)
    }
  }

  const users = stats?.users || {}
  const storage = stats?.storage || {}
  const sessions = stats?.sessions || {}
  const mediaBudgetLimits = mediaBudget?.limits || {}
  const mediaBudgetUsage = mediaBudget?.usage || {}

  // Diagnostics fetch only after an explicit user selection (B-S5): no
  // first-user auto-preload on mount. Selection and policy-id changes are
  // debounced (300ms) so typing never fires a call per keystroke.
  React.useEffect(() => {
    if (adminGuard || mediaBudgetUserId === null) {
      return
    }
    if (mediaBudgetTimerRef.current) {
      clearTimeout(mediaBudgetTimerRef.current)
    }
    mediaBudgetTimerRef.current = setTimeout(() => {
      void loadMediaBudget(mediaBudgetUserId, mediaBudgetPolicyId)
    }, 300)
  }, [adminGuard, loadMediaBudget, mediaBudgetPolicyId, mediaBudgetUserId])

  React.useEffect(() => {
    return () => {
      if (mediaBudgetTimerRef.current) {
        clearTimeout(mediaBudgetTimerRef.current)
      }
    }
  }, [])

  const handleUserTableChange = (pagination: any) => {
    const page = pagination.current || 1
    const pageSize = pagination.pageSize || usersPageSize
    setUsersPage(page)
    setUsersPageSize(pageSize)
  }

  const handleUserFilterChange = (nextRole?: string, nextActive?: string) => {
    const role = typeof nextRole === "string" && nextRole.length > 0 ? nextRole : undefined
    const active = typeof nextActive === "string" && nextActive.length > 0 ? nextActive : undefined
    setUserRoleFilter(role)
    setUserActiveFilter(active)
    setUsersPage(1)
  }

  const handleToggleUserActive = React.useCallback((user: AdminUserSummary, nextActive: boolean) => {
    if (!config || updatingUserId !== null || nextActive === user.is_active) return
    setUserChangeError(null)
    setUserChange({ user, patch: { is_active: nextActive } })
  }, [config, updatingUserId])

  const handleUnlockUser = React.useCallback((user: AdminUserSummary) => {
    if (!config || updatingUserId !== null) return
    setUserChangeError(null)
    setUserChange({ user, patch: { security_unlock: true } })
  }, [config, updatingUserId])

  const closeUserChange = () => {
    if (userChangeSubmitting.current) return
    userChangeForm.resetFields()
    setUserChange(null)
    setUserChangeError(null)
  }

  const confirmUserChange = async (values: { reason: string; admin_password?: string }) => {
    if (!userChange || !config || userChangeSubmitting.current) return
    userChangeSubmitting.current = true
    const controller = new AbortController()
    userChangeRequest.current = controller
    setUpdatingUserId(userChange.user.id)
    setUserChangeError(null)
    try {
      const credentials = {
        reason: values.reason.trim(),
        ...(values.admin_password ? { admin_password: values.admin_password } : {})
      }
      const requestOptions = { configSnapshot: { ...config }, abortSignal: controller.signal }
      const unlocking = "security_unlock" in userChange.patch
      let unlocked = false
      if (unlocking) {
        unlocked = (await tldwClient.securityUnlockAdminUser(userChange.user.id, credentials, requestOptions)).unlocked
      } else {
        await tldwClient.updateAdminUser(userChange.user.id, { ...userChange.patch, ...credentials }, requestOptions)
      }
      if (controller.signal.aborted) return
      userChangeForm.resetFields()
      setUserChange(null)
      await refreshUsersAfterWrite()
      if (!controller.signal.aborted) {
        if (!unlocking) message.success(t("settings:admin.users.updated", "User updated"))
        else if (unlocked) message.success(t("settings:admin.users.unlocked", "Account unlocked"))
        else message.info(t("settings:admin.users.notLocked", "This account was not locked."))
      }
    } catch (err) {
      if (controller.signal.aborted) return
      const fallback = "security_unlock" in userChange.patch
        ? t("settings:admin.users.unlockFailed", "Unable to unlock the account")
        : t("settings:admin.users.updateFailed", "Unable to update user")
      setUserChangeError(sanitizeAdminErrorMessage(err, fallback))
    } finally {
      userChangeSubmitting.current = false
      if (!controller.signal.aborted) {
        userChangeRequest.current = null
        setUpdatingUserId(null)
      }
    }
  }

  // The reset endpoint requires the admin to supply the temporary password
  // and an audit reason; generate a strong one and reveal it exactly once so
  // the admin can hand it to the user.
  const generateTemporaryPassword = (): string => {
    const bytes = new Uint8Array(12)
    crypto.getRandomValues(bytes)
    const encoded = Array.from(bytes, (b) =>
      "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789".charAt(b % 57)
    ).join("")
    return `T!${encoded}`
  }

  const handleResetUserPassword = React.useCallback(
    async (user: AdminUserSummary) => {
      const temporaryPassword = generateTemporaryPassword()
      try {
        setUpdatingUserId(user.id)
        await tldwClient.resetAdminUserPassword(user.id, {
          temporary_password: temporaryPassword,
          reason: "Admin-initiated password reset from Server Admin",
          force_password_change: true
        })
        setResetPasswordResult({
          username: user.username,
          temporaryPassword
        })
      } catch (e) {
        message.error(
          sanitizeAdminErrorMessage(
            e,
            t("settings:admin.users.resetPasswordFailed", "Failed to reset the password")
          )
        )
      } finally {
        setUpdatingUserId(null)
      }
    },
    [message, t]
  )

  const handleChangeUserRole = React.useCallback((user: AdminUserSummary, role: string) => {
    if (!config || updatingUserId !== null || role === user.role || (role !== "user" && role !== "admin")) return
    setUserChangeError(null)
    setUserChange({ user, patch: { role } })
  }, [config, updatingUserId])

  const handleCreateRole = async (values: { name: string; description?: string }) => {
    const signal = roleWriteLifetime.current?.signal
    const name = values.name.trim()
    if (!signal || signal.aborted || !name) return
    setCreatingRole(true)
    setCreateRoleError(null)
    try {
      await tldwClient.createAdminRole(name, values.description?.trim() || undefined, {
        configSnapshot: config, abortSignal: signal
      })
      if (signal.aborted) return
      roleForm.resetFields()
      await loadRoles()
    } catch (err) {
      if (!signal.aborted) setCreateRoleError(sanitizeAdminErrorMessage(err, ""))
    } finally {
      if (!signal.aborted) setCreatingRole(false)
    }
  }

  const handleDeleteRole = React.useCallback(
    async (roleId: number) => {
      const signal = roleWriteLifetime.current?.signal
      if (!signal || signal.aborted) return
      setDeletingRoleId(roleId)
      setDeleteRoleError(null)
      try {
        await tldwClient.deleteAdminRole(roleId, { configSnapshot: config, abortSignal: signal })
        if (!signal.aborted) await loadRoles()
      } catch (err) {
        if (!signal.aborted) setDeleteRoleError({ id: roleId, message: sanitizeAdminErrorMessage(err, "") })
      } finally {
        if (!signal.aborted) setDeletingRoleId(null)
      }
    },
    [config, loadRoles]
  )

  const userRoleOptions = React.useMemo(() => [
    { label: "user", value: "user" },
    { label: "admin", value: "admin" }
  ], [])

  // Memoized table columns/options: rebuilding these arrays on every page
  // render re-rendered the (paged) users and roles tables even when nothing
  // they consume changed (C-S5).
  const userColumns = React.useMemo(
    () => [
    {
      title: t("settings:admin.users.username", "Username"),
      dataIndex: "username",
      key: "username",
      render: (username: string, record: AdminUserSummary) => (
        <>
          {username}
          {record.security_locked_at ? (
            <>
              {" "}
              <Badge variant="danger">{t("settings:admin.users.lockedLabel", "Locked")}</Badge>
              <span className="sr-only">
                {t("settings:admin.users.lockedSince", "since {time}", {
                  // Intl's formatter throws on an invalid date: an unreadable time is shown as it is.
                  time: Number.isNaN(Date.parse(record.security_locked_at))
                    ? record.security_locked_at
                    : formatAdminDateTime(record.security_locked_at)
                })}
              </span>
            </>
          ) : null}
        </>
      )
    },
    {
      title: t("settings:admin.users.email", "Email"),
      dataIndex: "email",
      key: "email"
    },
    {
      title: t("settings:admin.users.role", "Role"),
      dataIndex: "role",
      key: "role",
      render: (role: string, record: AdminUserSummary) => (
        <Select
          size="small"
          value={role}
          style={{ minWidth: 120 }}
          onChange={(value) => handleChangeUserRole(record, value)}
          loading={updatingUserId === record.id}
          options={userRoleOptions}
          disabled={!config || updatingUserId !== null}
        />
      )
    },
    {
      title: t("settings:admin.users.active", "Active"),
      dataIndex: "is_active",
      key: "is_active",
      render: (value: boolean, record: AdminUserSummary) => (
        <Switch
          size="small"
          checked={Boolean(value)}
          disabled={!config || updatingUserId !== null}
          onChange={(checked) => handleToggleUserActive(record, checked)}
          loading={updatingUserId === record.id}
        />
      )
    },
    {
      title: t("settings:admin.users.verified", "Verified"),
      dataIndex: "is_verified",
      key: "is_verified",
      render: (value: boolean) =>
        value ? (
          <Tag color="green">
            {t("settings:admin.users.verifiedLabel", "Verified")}
          </Tag>
        ) : (
          <Tag>
            {t("settings:admin.users.unverifiedLabel", "Unverified")}
          </Tag>
        )
    },
    {
      title: t("settings:admin.users.storage", "Storage"),
      key: "storage",
      render: (_: any, record: AdminUserSummary) => (
        <span>
          {formatMegabytesForAdmin(record.storage_used_mb)} /{" "}
          {formatMegabytesForAdmin(record.storage_quota_mb)}
        </span>
      )
    },
    {
      title: t("settings:admin.users.actions", "Actions"),
      key: "actions",
      render: (_: any, record: AdminUserSummary) => (
        <Space size="small">
        {record.security_locked_at ? (
          <Button
            size="small"
            aria-label={t("settings:admin.users.unlockUser", "Unlock {{username}}", { username: record.username })}
            disabled={!config || updatingUserId !== null}
            onClick={() => handleUnlockUser(record)}
          >
            {t("settings:admin.users.unlock", "Unlock")}
          </Button>
        ) : null}
        <Popconfirm
          title={t(
            "settings:admin.users.resetPasswordConfirm",
            "Reset {{username}}'s password? They must set a new one on next login.",
            { username: record.username }
          )}
          okText={t("settings:admin.users.resetPasswordOk", "Reset password")}
          onConfirm={() => handleResetUserPassword(record)}
        >
          <Button size="small" loading={updatingUserId === record.id}>
            {t("settings:admin.users.resetPassword", "Reset password")}
          </Button>
        </Popconfirm>
        </Space>
      )
    }
    ],
    [t, updatingUserId, userRoleOptions, config, handleChangeUserRole, handleToggleUserActive, handleUnlockUser, handleResetUserPassword]
  )

  const rolesColumns = React.useMemo(
    () => [
      {
        title: t("settings:admin.roles.name", "Name"),
        dataIndex: "name",
        key: "name"
      },
      {
        title: t("settings:admin.roles.description", "Description"),
        dataIndex: "description",
        key: "description",
        render: (value: string | null | undefined) =>
          value || (
            <Text type="secondary">
              {t(
                "settings:admin.roles.noDescription",
                "No description provided"
              )}
            </Text>
          )
      },
      {
        title: t("settings:admin.roles.system", "System"),
        dataIndex: "is_system",
        key: "is_system",
        render: (value: boolean) =>
          value ? (
            <Tag color="blue">
              {t("settings:admin.roles.systemLabel", "System")}
            </Tag>
          ) : (
            <Tag>
              {t("settings:admin.roles.customLabel", "Custom")}
            </Tag>
          )
      },
      {
        title: t("settings:admin.roles.actions", "Actions"),
        key: "actions",
        render: (_: any, record: AdminRole) =>
          record.is_system ? null : (
            <>
              <Popconfirm
                title={t(
                  "settings:admin.roles.deleteConfirmTitle",
                  "Delete role?"
                )}
                description={t(
                  "settings:admin.roles.deleteConfirmDescription",
                  "This will remove the role from the server. Existing users will lose this role."
                )}
                okText={t("common:confirm", "Confirm")}
                okButtonProps={{ "aria-label": t("common:confirm", "Confirm") }}
                cancelText={t("common:cancel", "Cancel")}
                onConfirm={() => handleDeleteRole(record.id)}>
                <Button
                  danger
                  size="small"
                  aria-label={t("common:delete", "Delete")}
                  aria-busy={deletingRoleId === record.id}
                  disabled={deletingRoleId !== null && deletingRoleId !== record.id}
                  loading={deletingRoleId === record.id}>
                  {t("common:delete", "Delete")}
                </Button>
              </Popconfirm>
              {deleteRoleError?.id === record.id && (
                <Alert variant="error" title={t("settings:adminRbac.roleDeleteFailed", "Failed to delete role")}>
                  {deleteRoleError.message}
                </Alert>
              )}
            </>
          )
      }
    ],
    [t, handleDeleteRole, deletingRoleId, deleteRoleError]
  )

  const mediaBudgetUserOptions = React.useMemo(
    () =>
      (usersData?.users || []).map((user) => ({
        label: `${user.username} (#${user.id})`,
        value: user.id
      })),
    [usersData]
  )

  return (
    <PageShell>
      <Space orientation="vertical" size="large" className="w-full py-6">
        {adminGuard && (
          adminGuard === "forbidden" ? (
            <PermissionNotice
              className="mb-4"
              title={t(
                "settings:admin.adminGuardForbiddenTitle",
                "Admin access required for these controls"
              )}
              message={t(
                "settings:admin.adminGuardForbiddenBody",
                "Sign in as an admin user on your tldw server to view and manage users, roles, and system statistics."
              )}
              primaryAction={{
                label: t(
                  "settings:admin.adminGuardRequestAccess",
                  "Request access"
                ),
                onClick: openAdminDocumentation
              }}
            >
              <span>
                <a
                  href={TLDW_SERVER_DOCUMENTATION_URL}
                  target="_blank"
                  rel="noopener noreferrer">
                  {t(
                    "settings:admin.adminGuardLearnMore",
                    "Learn more in the tldw server documentation."
                  )}
                </a>
              </span>
            </PermissionNotice>
          ) : (
            <RecoveryCallout
              state="blocked"
              className="mb-4"
              title={t(
                "settings:admin.adminGuardNotFoundTitle",
                "Admin APIs are not available on this server"
              )}
              message={t(
                "settings:admin.adminGuardNotFoundBody",
                "This tldw server does not expose the /admin endpoints, or they are disabled. Upgrade or reconfigure the server to enable these views."
              )}
              primaryAction={{
                label: t(
                  "settings:admin.adminGuardEnableApis",
                  "Review server configuration"
                ),
                onClick: openAdminDocumentation
              }}
            >
              <a
                href={TLDW_SERVER_DOCUMENTATION_URL}
                target="_blank"
                rel="noopener noreferrer">
                {t(
                  "settings:admin.adminGuardLearnMore",
                  "Learn more in the tldw server documentation."
                )}
              </a>
            </RecoveryCallout>
          )
        )}
        {adminGuard && (
          <Text type="secondary">
            {t(
              "settings:admin.adminGuardLimitedInfo",
              "Admin-level details and controls are hidden until admin APIs are available."
            )}
          </Text>
        )}
        <div>
          <Title level={1} style={{ fontSize: 30 }}>{t("option:header.adminServer", "Server Admin")}</Title>
          <Text type="secondary">
            {t(
              "settings:admin.serverIntro",
              "Monitor core stats and configuration for your connected tldw server."
            )}
          </Text>
        </div>

        {config && (
          <Card title={t("settings:admin.connectionCardTitle", "Connection")} size="small">
            <Descriptions column={1} size="small">
              <Descriptions.Item label={t("settings:admin.serverUrl", "Server URL")}>
                {config.serverUrl || "–"}
              </Descriptions.Item>
              <Descriptions.Item label={t("settings:admin.authMode", "Auth mode")}>
                {config.authMode || "single-user"}
              </Descriptions.Item>
            </Descriptions>
            {adminGuard && (
              <Text type="secondary">
                {t(
                  "settings:admin.adminGuardConnectionHint",
                  "Only basic connection details are shown; admin dashboards are disabled until admin APIs are available."
                )}
              </Text>
            )}
          </Card>
        )}

        {!adminGuard && (
          <>
            <Card
              title={t("settings:admin.systemStatsTitle", "System statistics")}
              loading={loading}
              extra={
                <Button size="small" onClick={handleRefresh} disabled={loading}>
                  {t("common:refresh", "Refresh")}
                </Button>
              }>
              {error && (
                <StatePanel
                  state="error"
                  title={t("settings:admin.systemStatsError", "Unable to load system statistics")}
                  message={error}
                  className="mb-3"
                  primaryAction={{
                    label: t("common:retry", "Retry"),
                    onClick: handleRefresh,
                    disabled: loading
                  }}
                />
              )}
              {stats ? (
                <Space orientation="vertical" size="large" className="w-full">
                  <Descriptions title={t("settings:admin.userStats", "Users")} column={3} size="small">
                    <Descriptions.Item label={t("settings:admin.users.total", "Total")}>
                      {users.total ?? "–"}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.users.active", "Active")}>
                      {users.active ?? "–"}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.users.admins", "Admins")}>
                      {users.admins ?? "–"}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.users.verified", "Verified")}>
                      {users.verified ?? "–"}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.users.new30d", "New (30d)")}>
                      {users.new_last_30d ?? "–"}
                    </Descriptions.Item>
                  </Descriptions>

                  <Descriptions
                    title={t("settings:admin.storageStats", "Storage")}
                    column={3}
                    size="small">
                    <Descriptions.Item label={t("settings:admin.storage.totalUsed", "Total used")}>
                      {formatMegabytesForAdmin(storage.total_used_mb)}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.storage.totalQuota", "Total quota")}>
                      {formatMegabytesForAdmin(storage.total_quota_mb)}
                    </Descriptions.Item>
                    <Descriptions.Item
                      label={t("settings:admin.storage.averageUsed", "Average used")}>
                      {formatMegabytesForAdmin(storage.average_used_mb)}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.storage.maxUsed", "Max used")}>
                      {formatMegabytesForAdmin(storage.max_used_mb)}
                    </Descriptions.Item>
                  </Descriptions>

                  <Descriptions title={t("settings:admin.sessionStats", "Sessions")} column={2} size="small">
                    <Descriptions.Item label={t("settings:admin.sessions.active", "Active sessions")}>
                      {sessions.active ?? "–"}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.sessions.uniqueUsers", "Unique users")}>
                      {sessions.unique_users ?? "–"}
                    </Descriptions.Item>
                  </Descriptions>
                </Space>
              ) : !loading && !error ? (
                <StatePanel
                  state="empty"
                  title={t(
                    "settings:admin.systemStatsEmptyTitle",
                    "No system statistics"
                  )}
                  message={t("settings:admin.systemStatsEmpty", "No system statistics available yet.")}
                  primaryAction={{
                    label: t("common:refresh", "Refresh"),
                    onClick: handleRefresh
                  }}
                />
              ) : null}
            </Card>

            <Card
              title={t("settings:admin.usersAndRolesTitle", "Users & roles")}
              extra={
                <Space size="small">
                  {config?.authMode === "multi-user" && (
                    <Button size="small" type="primary" onClick={() => {
                      createUserForm.resetFields()
                      setCreateUserError(null)
                      setCreateUserOpen(true)
                    }}>
                      {t("settings:admin.users.create", "Create user")}
                    </Button>
                  )}
                  <Button
                    size="small"
                    onClick={() => void usersQuery.refetch()}
                    disabled={usersLoading}>
                    {t("common:refresh", "Refresh")}
                  </Button>
                  <Button size="small" onClick={() => void loadRoles()} disabled={rolesLoading}>
                    {t("settings:admin.roles.refresh", "Refresh roles")}
                  </Button>
                </Space>
              }>
              <Space orientation="vertical" size="middle" className="w-full">
                {usersError && (
                  <StatePanel
                    state="error"
                    title={t("settings:admin.usersError", "Unable to load users")}
                    message={usersError}
                    primaryAction={{
                      label: t("common:retry", "Retry"),
                      onClick: () => void usersQuery.refetch()
                    }}
                  />
                )}
                <Space align="center" wrap>
                  <Text strong>
                    {t("settings:admin.users.filtersTitle", "Filters")}
                  </Text>
                  <Select
                    size="small"
                    allowClear
                    placeholder={t("settings:admin.users.filterRole", "Role")}
                    value={userRoleFilter}
                    style={{ minWidth: 140 }}
                    onChange={(value) => handleUserFilterChange(value, userActiveFilter)}
                    options={[
                      { label: "user", value: "user" },
                      { label: "admin", value: "admin" },
                      { label: "service", value: "service" }
                    ]}
                  />
                  <Select
                    size="small"
                    allowClear
                    placeholder={t("settings:admin.users.filterActive", "Status")}
                    value={userActiveFilter}
                    style={{ minWidth: 160 }}
                    onChange={(value) => handleUserFilterChange(userRoleFilter, value)}
                    options={[
                      {
                        label: t("settings:admin.users.filterActiveOnly", "Active only"),
                        value: "active"
                      },
                      {
                        label: t("settings:admin.users.filterInactiveOnly", "Inactive only"),
                        value: "inactive"
                      }
                    ]}
                  />
                </Space>

                <Table<AdminUserSummary>
                  size="small"
                  rowKey="id"
                  scroll={{ x: "max-content" }}
                  loading={usersLoading}
                  dataSource={usersData?.users || []}
                  columns={userColumns as any}
                  pagination={{
                    current: usersPage,
                    pageSize: usersPageSize,
                    total: usersData?.total || 0,
                    showSizeChanger: true
                  }}
                  onChange={handleUserTableChange}
                />
                {/* Never blame the user's filters for a failed fetch: the
                    empty panel only renders when the request succeeded, and
                    only mentions filters when filters are actually set
                    (2026-09 UX audit finding S4). */}
                {!usersLoading &&
                  !usersError &&
                  (usersData?.users || []).length === 0 && (
                    <StatePanel
                      state="empty"
                      title={t("settings:admin.users.emptyTitle", "No users found")}
                      message={
                        userRoleFilter || userActiveFilter
                          ? t(
                              "settings:admin.users.emptyFiltered",
                              "No users match the current filters."
                            )
                          : t(
                              "settings:admin.users.emptyNoFilters",
                              "This server has no user accounts yet."
                            )
                      }
                      primaryAction={{
                        label: t("common:refresh", "Refresh"),
                        onClick: () => void usersQuery.refetch()
                      }}
                    />
                  )}

                <Divider />

                {rolesError && (
                  <Alert
                    variant="error"
                    title={t("settings:admin.rolesError", "Unable to load roles")}>
                    {rolesError}
                  </Alert>
                )}

                <Space orientation="vertical" size="small" className="w-full">
                  <Text strong>
                    {t("settings:admin.roles.title", "Roles")}
                  </Text>
                  <Table<AdminRole>
                    size="small"
                    rowKey="id"
                    scroll={{ x: "max-content" }}
                    loading={rolesLoading}
                    dataSource={roles}
                    pagination={false}
                    columns={rolesColumns}
                  />
                  <Form
                    form={roleForm}
                    layout="inline"
                    className="mt-2 flex flex-wrap gap-2"
                    onFinish={handleCreateRole}>
                    <Form.Item
                      name="name"
                      rules={[
                        {
                          required: true,
                          message: t(
                            "settings:admin.roles.nameRequired",
                            "Enter a role name"
                          )
                        }
                      ]}>
                      <Input
                        size="small"
                        placeholder={t(
                          "settings:admin.roles.namePlaceholder",
                          "Role name (e.g. analyst)"
                        )}
                      />
                    </Form.Item>
                    <Form.Item name="description">
                      <Input
                        size="small"
                        placeholder={t(
                          "settings:admin.roles.descriptionPlaceholder",
                          "Optional description"
                        )}
                        style={{ minWidth: 220 }}
                      />
                    </Form.Item>
                    <Form.Item>
                      <Button
                        type="primary"
                        size="small"
                        htmlType="submit"
                        aria-label={t("settings:admin.roles.create", "Create role")}
                        aria-busy={creatingRole}
                        loading={creatingRole}>
                        {t("settings:admin.roles.create", "Create role")}
                      </Button>
                    </Form.Item>
                  </Form>
                  {createRoleError !== null && (
                    <Alert variant="error" title={t("settings:adminRbac.roleCreateFailed", "Failed to create role")}>
                      {createRoleError}
                    </Alert>
                  )}
                </Space>
              </Space>
            </Card>

            <Card
              title={t("settings:admin.mediaBudget.title", "Media ingestion budget")}
              loading={mediaBudgetLoading}
              extra={
                <Space size="small">
                  <Button
                    size="small"
                    onClick={() =>
                      mediaBudgetUserId !== null
                        ? loadMediaBudget(mediaBudgetUserId, mediaBudgetPolicyId)
                        : undefined
                    }
                    disabled={mediaBudgetUserId === null || mediaBudgetLoading}>
                    {t("common:refresh", "Refresh")}
                  </Button>
                </Space>
              }>
              <Space orientation="vertical" size="middle" className="w-full">
                <Space wrap align="center">
                  <Select
                    size="small"
                    style={{ minWidth: 220 }}
                    value={mediaBudgetUserId ?? undefined}
                    placeholder={t("settings:admin.mediaBudget.user", "User")}
                    onChange={(value) => setMediaBudgetUserId(value)}
                    options={mediaBudgetUserOptions}
                  />
                  <Input
                    size="small"
                    style={{ width: 180 }}
                    value={mediaBudgetPolicyId}
                    onChange={(event) => setMediaBudgetPolicyId(event.target.value || "media.default")}
                    placeholder={t("settings:admin.mediaBudget.policy", "Policy ID")}
                  />
                </Space>

                {mediaBudgetError && (
                  <Alert
                    variant="error"
                    title={t(
                      "settings:admin.mediaBudget.errorTitle",
                      "Unable to load media ingestion budget diagnostics"
                    )}>
                    {mediaBudgetError}
                  </Alert>
                )}

                {mediaBudget ? (
                  <Descriptions
                    size="small"
                    column={2}
                    title={t("settings:admin.mediaBudget.current", "Current diagnostics")}>
                    <Descriptions.Item label={t("settings:admin.mediaBudget.status", "Status")}>
                      {mediaBudget.status || "–"}
                    </Descriptions.Item>
                    <Descriptions.Item label={t("settings:admin.mediaBudget.entity", "Entity")}>
                      {mediaBudget.entity || "–"}
                    </Descriptions.Item>
                    <Descriptions.Item
                      label={t("settings:admin.mediaBudget.jobsLimit", "Jobs max concurrent")}>
                      {mediaBudgetLimits.jobs_max_concurrent ?? "–"}
                    </Descriptions.Item>
                    <Descriptions.Item
                      label={t("settings:admin.mediaBudget.jobsActive", "Jobs active")}>
                      {mediaBudgetUsage.jobs_active ?? "–"}
                    </Descriptions.Item>
                    <Descriptions.Item
                      label={t("settings:admin.mediaBudget.bytesCap", "Daily ingestion bytes cap")}>
                      {formatBytesForAdmin(mediaBudgetLimits.ingestion_bytes_daily_cap)}
                    </Descriptions.Item>
                    <Descriptions.Item
                      label={t("settings:admin.mediaBudget.bytesUsed", "Daily ingestion bytes used")}>
                      {formatBytesForAdmin(mediaBudgetUsage.ingestion_bytes_daily_used)}
                    </Descriptions.Item>
                    <Descriptions.Item
                      label={t("settings:admin.mediaBudget.bytesRemaining", "Daily ingestion bytes remaining")}>
                      {formatBytesForAdmin(
                        mediaBudgetUsage.ingestion_bytes_daily_remaining
                      )}
                    </Descriptions.Item>
                    <Descriptions.Item
                      label={t("settings:admin.mediaBudget.retryAfter", "Retry after (seconds)")}>
                      {formatRetryAfterForAdmin(mediaBudget.retry_after)}
                    </Descriptions.Item>
                  </Descriptions>
                ) : (
                  <StatePanel
                    state="empty"
                    title={t(
                      "settings:admin.mediaBudget.emptyTitle",
                      "No media budget diagnostics"
                    )}
                    message={t(
                      "settings:admin.mediaBudget.empty",
                      "Select a user to inspect media ingestion limits and usage."
                    )}
                    primaryAction={{
                      label: t("common:refresh", "Refresh"),
                      onClick: () => {
                        if (mediaBudgetUserId !== null) {
                          void loadMediaBudget(
                            mediaBudgetUserId,
                            mediaBudgetPolicyId
                          )
                        }
                      },
                      disabled: mediaBudgetUserId === null
                    }}
                  />
                )}
              </Space>
            </Card>
          </>
        )}

        {/* One-time setup task: placed after the recurring operational cards
            (health, users, budgets) per the 2026-09 UX audit (#2878). */}
        <AdminAudioInstallerCard />
      </Space>

      {userChange && (
        <Modal
          title={t("settings:admin.users.confirmChange", "Confirm user change")}
          open
          confirmLoading={updatingUserId !== null}
          okText={t("settings:admin.users.confirm", "Confirm change")}
          cancelText={t("common:cancel", "Cancel")}
          cancelButtonProps={{ disabled: updatingUserId !== null }}
          closable={updatingUserId === null}
          onCancel={closeUserChange}
          onOk={() => userChangeForm.submit()}
        >
          <p>
            {"security_unlock" in userChange.patch
              ? t("settings:admin.users.unlock", "Unlock")
              : "is_active" in userChange.patch
              ? (userChange.patch.is_active ? t("settings:admin.users.activate", "Activate") : t("settings:admin.users.deactivate", "Deactivate"))
              : t("settings:admin.users.changeRole", "Change role")}
            {": "}{userChange.user.username}
            {"role" in userChange.patch ? " → " + userChange.patch.role : ""}
          </p>
          {"security_unlock" in userChange.patch && (
            <p>{t("settings:admin.users.unlockBody", "An account its owner locked may have been compromised. After unlocking, any existing password can be used again. Earlier sessions and tokens stay invalid. API keys created in the 7 days before the lock stay suspended until the user restores them.")}</p>
          )}
          <Form form={userChangeForm} name="admin-user-change" layout="vertical" onFinish={confirmUserChange} disabled={updatingUserId !== null}>
            {userChangeError && <Alert variant="error" title={userChangeError} />}
            <Form.Item name="reason" label={t("settings:admin.users.auditReason", "Audit reason")} rules={[{
              required: true, min: 8, max: 500,
              transform: (value) => String(value || "").trim(),
              message: t("settings:admin.users.auditReasonRule", "Enter an audit reason of 8–500 characters.")
            }]}>
              <Input.TextArea rows={3} maxLength={500} />
            </Form.Item>
            <Form.Item name="admin_password" label={t("settings:admin.users.adminPassword", "Your current admin password")}
              extra={config?.authMode === "single-user"
                ? t("settings:admin.users.adminPasswordOptional", "Required only when your server enforces admin reauthentication.")
                : t("settings:admin.users.adminPasswordHelp", "Confirm with your own existing password, not this user's password.")}
              rules={[{ required: config?.authMode !== "single-user", whitespace: true, min: 8, max: 128,
                message: t("settings:admin.users.adminPasswordRule", "Enter your current admin password (8–128 characters).") }]}>
              <Input.Password autoComplete="current-password" />
            </Form.Item>
          </Form>
        </Modal>
      )}
      <Modal
        title={t("settings:admin.users.resetPasswordDoneTitle", "Temporary password created")}
        open={Boolean(resetPasswordResult)}
        onCancel={() => setResetPasswordResult(null)}
        onOk={() => setResetPasswordResult(null)}
        okText={t("common:done", "Done")}
        cancelButtonProps={{ style: { display: "none" } }}
      >
        {resetPasswordResult ? (
          <div data-testid="admin-reset-password-result">
            <p>
              {t(
                "settings:admin.users.resetPasswordDoneBody",
                "Share this temporary password with {{username}} - it will not be shown again. They must set a new password on next login.",
                { username: resetPasswordResult.username }
              )}
            </p>
            <code className="block break-all rounded border border-border bg-surface2 px-3 py-2 font-mono text-sm">
              {resetPasswordResult.temporaryPassword}
            </code>
            <Button
              size="small"
              type="primary"
              className="mt-2"
              onClick={() => {
                void navigator.clipboard
                  ?.writeText(resetPasswordResult.temporaryPassword)
                  .then(() =>
                    message.success(
                      t("settings:admin.users.resetPasswordCopied", "Copied")
                    )
                  )
              }}
            >
              {t("settings:admin.users.resetPasswordCopy", "Copy password")}
            </Button>
          </div>
        ) : null}
      </Modal>
      <Modal
        title={t("settings:admin.users.create", "Create user")}
        open={createUserOpen}
        confirmLoading={creatingUser}
        okText={t("settings:admin.users.create", "Create user")}
        onCancel={() => {
          if (creatingUser) return
          setCreateUserOpen(false)
          createUserForm.resetFields()
        }}
        onOk={() => createUserForm.submit()}
      >
        <Form
          form={createUserForm}
          layout="vertical"
          initialValues={{ role: "user" }}
          onFinish={async (values) => {
            setCreatingUser(true)
            setCreateUserError(null)
            try {
              await tldwClient.createAdminUser({
                username: values.username.trim(),
                email: values.email.trim(),
                password: values.password,
                role: values.role
              })
              setCreateUserOpen(false)
              createUserForm.resetFields()
              await refreshUsersAfterWrite()
              message.success(t("settings:admin.users.created", "User created"))
            } catch (err) {
              setCreateUserError(sanitizeAdminErrorMessage(err, t("settings:admin.users.createFailed", "Unable to create user")))
            } finally {
              setCreatingUser(false)
            }
          }}
        >
          {createUserError && <Alert variant="error" title={createUserError} />}
          <Form.Item name="username" label={t("settings:admin.users.username", "Username")} rules={[
            { required: true, min: 3, max: 50, pattern: /^[a-zA-Z0-9_-]+$/, message: t("settings:admin.users.usernameRule", "Use 3–50 letters, numbers, underscores, or hyphens.") }
          ]}>
            <Input autoComplete="off" />
          </Form.Item>
          <Form.Item name="email" label={t("settings:admin.users.email", "Email")} rules={[{ required: true, type: "email" }]}>
            <Input autoComplete="off" />
          </Form.Item>
          <Form.Item
            name="password"
            label={t("settings:admin.users.password", "Password")}
            extra={t("settings:admin.users.passwordGuidance", "Use a long, unique password with uppercase and lowercase letters, a number, and a symbol. Avoid your username and sequences or repeats of three characters.")}
            rules={[{ required: true, min: 10, max: 128 }]}
          >
            <Input.Password autoComplete="new-password" />
          </Form.Item>
          <Form.Item name="role" label={t("settings:admin.users.role", "Role")} rules={[{ required: true }]}>
            <Select options={[{ value: "user", label: "User" }, { value: "admin", label: "Administrator" }]} />
          </Form.Item>
        </Form>
      </Modal>
    </PageShell>
  )
}

export default ServerAdminPage
