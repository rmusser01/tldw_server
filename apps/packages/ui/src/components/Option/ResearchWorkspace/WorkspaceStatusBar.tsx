import React from "react"
import { useTranslation } from "react-i18next"
import { Tooltip, Modal, Button } from "antd"
import { Loader2, Trash2 } from "lucide-react"
import { getDesignSystemState } from "@/design-system"
import { useConnectionStore } from "@/store/connection"
import { useWorkspaceStore } from "@/store/workspace"
import { deriveConnectionUxState, type ConnectionUxState } from "@/types/connection"
import { WORKSPACE_STORAGE_KEY } from "@/store/workspace-events"
import type { WorkspaceVectorSummary } from "@/types/workspace"

type ConnectionTone = {
  label: string
  detail: string
  description: string
  toneClass: string
  dotClass: string
}

type WorkspaceContextStatus = {
  label: string
  detail: string
  severity: "info" | "warning" | "error"
}

interface WorkspaceStatusBarProps {
  vectorSearch?: WorkspaceVectorSummary
  /** Approximate persisted workspace payload bytes in local storage */
  storageUsedBytes?: number
  /** Estimated available local storage budget for workspace payload data */
  storageQuotaBytes?: number
  /** Active operation labels shown in the status bar */
  activeOperations?: string[]
  /** Non-spinning recovery/status notices shown in the status bar */
  statusMessages?: string[]
  /** Optional compact action for status/recovery details */
  statusAction?: {
    label: string
    ariaLabel?: string
    onClick: () => void
    disabled?: boolean
  }
  /** Rollout gate for status/guardrails surfaces */
  statusGuardrailsEnabled?: boolean
  /** Workspace/server-context state layered on top of raw backend connectivity. */
  workspaceContextStatus?: WorkspaceContextStatus | null
  /** Render a denser variant for constrained mobile layouts. */
  compact?: boolean
  /**
   * ADR-145: Hide raw localStorage quota bar when connected and healthy unless
   * storage pressure (>=80%) or recovery requires attention.
   */
  showLocalStorageMeter?: boolean
}

const deriveConnectionTone = (
  connectionState: ReturnType<typeof useConnectionStore.getState>["state"],
  workspaceContextStatus?: WorkspaceContextStatus | null
): ConnectionTone => {
  const ux = deriveConnectionUxState(connectionState)

  if (ux === "connected_ok") {
    if (
      workspaceContextStatus &&
      workspaceContextStatus.severity !== "info"
    ) {
      const isError = workspaceContextStatus.severity === "error"
      return {
        label: workspaceContextStatus.label,
        detail: workspaceContextStatus.detail,
        description: "",
        toneClass: isError ? "text-error" : "text-warning",
        dotClass: isError ? "bg-error" : "bg-warning"
      }
    }

    return {
      label: "Connected",
      detail: "Connection healthy",
      description: "",
      toneClass: "text-success",
      dotClass: "bg-success"
    }
  }
  if (
    ux === "testing" ||
    ux === "connected_degraded" ||
    ux === "demo_mode"
  ) {
    const degradedState = getDesignSystemState("degraded")

    return {
      label: degradedState.label,
      detail: "Connection degraded",
      description: "",
      toneClass: "text-warning",
      dotClass: "bg-warning"
    }
  }
  return {
    label: "Disconnected",
    detail: "Cannot reach backend",
    description: "",
    toneClass: "text-error",
    dotClass: "bg-error"
  }
}

export const WorkspaceStatusBar: React.FC<WorkspaceStatusBarProps> = ({
  vectorSearch,
  storageUsedBytes,
  storageQuotaBytes,
  activeOperations = [],
  statusMessages = [],
  statusAction,
  statusGuardrailsEnabled = true,
  workspaceContextStatus = null,
  compact = false,
  showLocalStorageMeter = false
}) => {
  const { t } = useTranslation(["playground", "common"])
  const connectionState = useConnectionStore((s) => s.state)
  const activeWorkspaceId = useWorkspaceStore((s) => s.workspaceId)
  const connection = deriveConnectionTone(connectionState, workspaceContextStatus)
  const connectionUxState: ConnectionUxState = deriveConnectionUxState(connectionState)
  const [storageModalOpen, setStorageModalOpen] = React.useState(false)
  const [storageRevision, setStorageRevision] = React.useState(0)
  const canRetryConnection =
    connectionUxState === "error_unreachable" ||
    connectionUxState === "error_auth"

  const storageItems = React.useMemo(() => {
    if (!storageModalOpen) return []
    const items: Array<{
      key: string
      workspaceId: string
      label: string
      bytes: number
      isActive: boolean
    }> = []
    try {
      const prefix = `${WORKSPACE_STORAGE_KEY}:workspace:`
      for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i)
        if (!key?.startsWith(prefix)) continue
        const value = localStorage.getItem(key)
        if (!value) continue
        const bytes = new Blob([value]).size
        const tail = key.slice(prefix.length)
        const workspaceId = tail.split(":")[0] || tail
        let label = workspaceId
        try {
          const parsed = JSON.parse(value)
          if (parsed?.state?.workspaceName) label = parsed.state.workspaceName
        } catch (err) {
          console.warn("WorkspaceStatusBar: localStorage error", err)
        }
        items.push({
          key,
          workspaceId,
          label,
          bytes,
          isActive: Boolean(activeWorkspaceId && workspaceId === activeWorkspaceId)
        })
      }
    } catch (err) {
      console.warn("WorkspaceStatusBar: localStorage error", err)
    }
    return items.sort((a, b) => b.bytes - a.bytes)
  }, [activeWorkspaceId, storageModalOpen, storageRevision])

  const handleConfirmDeleteStorageItem = React.useCallback(
    (item: { key: string; workspaceId: string; label: string; isActive: boolean }) => {
      if (item.isActive) return
      Modal.confirm({
        title: t(
          "playground:statusBar.confirmClearCacheTitle",
          "Clear cached workspace data?"
        ),
        content: t(
          "playground:statusBar.confirmClearCacheDescription",
          "This removes the local browser cache for \"{{name}}\". Server-synced workspaces can be reopened from Workspaces; unsynced local-only changes will be permanently lost.",
          { name: item.label }
        ),
        okText: t("playground:statusBar.clearCacheConfirm", "Clear cache"),
        okButtonProps: { danger: true },
        cancelText: t("common:cancel", "Cancel"),
        onOk: () => {
          try {
            localStorage.removeItem(item.key)
            setStorageRevision((rev) => rev + 1)
          } catch (err) {
            console.warn("WorkspaceStatusBar: localStorage error", err)
          }
        }
      })
    },
    [t]
  )

  const storageBar = React.useMemo(() => {
    if (
      typeof storageUsedBytes !== "number" ||
      !Number.isFinite(storageUsedBytes) ||
      storageUsedBytes < 0 ||
      typeof storageQuotaBytes !== "number" ||
      !Number.isFinite(storageQuotaBytes) ||
      storageQuotaBytes <= 0
    ) {
      return null
    }
    const ratio = Math.max(0, Math.min(1, storageUsedBytes / storageQuotaBytes))
    const usedMb = (storageUsedBytes / (1024 * 1024)).toFixed(1)
    const quotaMb = Math.round(storageQuotaBytes / (1024 * 1024))
    const toneClass =
      ratio >= 0.95
        ? "bg-error"
        : ratio >= 0.8
          ? "bg-warning"
          : "bg-primary/60"
    return { ratio, usedMb, quotaMb, toneClass }
  }, [storageUsedBytes, storageQuotaBytes])

  const shouldRenderStorageMeter =
    Boolean(storageBar) &&
    (showLocalStorageMeter ||
      (storageBar?.ratio ?? 0) >= 0.8 ||
      connectionUxState !== "connected_ok")

  if (!statusGuardrailsEnabled) return null

  return (
    <footer
      data-testid="workspace-status-bar"
      aria-label={t("playground:workspace.statusLabel", "Workspace status")}
      className={`flex shrink-0 items-center justify-between border-t border-border/60 bg-surface text-[11px] text-text-muted ${
        compact ? "min-h-6 px-2" : "h-7 px-3"
      }`}
    >
      <div className={`flex min-w-0 items-center ${compact ? "gap-2" : "gap-3"}`}>
        {/* Connection indicator */}
        <Tooltip title={connection.detail}>
          <span
            data-testid="workspace-statusbar-connection"
            className={`inline-flex items-center gap-1.5 ${connection.toneClass}`}
          >
            <span className={`inline-block h-2 w-2 rounded-full ${connection.dotClass}`} />
            {connection.label}
          </span>
        </Tooltip>
        {canRetryConnection && (
          <button
            type="button"
            data-testid="workspace-statusbar-retry"
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-error hover:bg-error/10 hover:text-error"
            onClick={() => {
              void useConnectionStore.getState().checkOnce()
            }}
          >
            {t("playground:statusBar.retry", "Retry")}
          </button>
        )}

        {/* Local cache mini progress — surfaced on offline/pressure or explicit request (ADR-145) */}
        {shouldRenderStorageMeter && storageBar && (
          <Tooltip
            title={t(
              "playground:statusBar.manageStorage",
              "Inspect offline browser cache"
            )}
          >
            <button
              type="button"
              data-testid="workspace-statusbar-storage"
              className={`items-center gap-1.5 hover:text-text ${
                compact ? "hidden sm:inline-flex" : "inline-flex"
              }`}
              onClick={() => setStorageModalOpen(true)}
            >
              <span className="relative inline-block h-1.5 w-16 overflow-hidden rounded-full bg-border/60">
                <span
                  className={`absolute inset-y-0 left-0 rounded-full transition-all motion-reduce:transition-none ${storageBar.toneClass}`}
                  style={{ width: `${Math.round(storageBar.ratio * 100)}%` }}
                />
              </span>
              <span>{storageBar.usedMb}/{storageBar.quotaMb} MB</span>
            </button>
          </Tooltip>
        )}
      </div>

      {/* Active operations */}
      <div className={`flex min-w-0 items-center ${compact ? "gap-2" : "gap-3"}`}>
        {vectorSearch && (
          <span role="status" aria-atomic="true" className="truncate">
            {t("playground:statusBar.vectorSearch", "Vector search for selected sources")}:{" "}
            <span aria-hidden="true">{vectorSearch.verified}/{vectorSearch.selected}</span>{" "}
            <span className="sr-only">
              {t("playground:sources.vectorSelectedCounts", {
                defaultValue: "{{verified}} of {{selected}} verified",
                verified: vectorSearch.verified,
                selected: vectorSearch.selected
              })}
            </span>{" "}
            {vectorSearch.selected === 0
              ? t("playground:statusBar.emptySelection", "No sources selected")
              : t(`playground:sources.vector.${vectorSearch.availability}`, {
                  not_configured: "Not configured",
                  unsupported: "Unsupported",
                  needs_indexing: "Not indexed",
                  ready: "Ready",
                  unknown: "Unknown",
                  repair_required: "Repair required"
                }[vectorSearch.availability])}
          </span>
        )}
        {statusMessages.length > 0 && (
          <div
            data-testid="workspace-statusbar-notice"
            role="status"
            aria-live="polite"
            className={`flex items-center gap-2 overflow-hidden text-warning ${
              compact ? "max-w-[38vw]" : "max-w-[42vw]"
            }`}
          >
            {statusMessages.map((message, index) => (
              <span key={`${message}-${index}`} className="truncate">
                {message}
              </span>
            ))}
          </div>
        )}
        {statusAction && (
          <button
            type="button"
            className="rounded px-1.5 py-0.5 text-[11px] font-medium text-warning transition hover:bg-warning/10 hover:text-warning disabled:cursor-not-allowed disabled:opacity-60"
            aria-label={statusAction.ariaLabel || statusAction.label}
            onClick={statusAction.onClick}
            disabled={statusAction.disabled}
          >
            {statusAction.label}
          </button>
        )}
        {activeOperations.length > 0 && (
          <div
            data-testid="workspace-statusbar-activity"
            role="status"
            aria-live="polite"
            className={`flex min-w-0 items-center ${compact ? "gap-1.5" : "gap-3"}`}
          >
            <Loader2 className="h-3 w-3 animate-spin text-primary motion-reduce:animate-none" />
            {activeOperations.map((op, i) => (
              <span key={i} className="inline-flex items-center gap-1">
                <span className="truncate">{op}</span>
                {i < activeOperations.length - 1 && (
                  <span className="text-text-subtle">&bull;</span>
                )}
              </span>
            ))}
          </div>
        )}
      </div>
      <Modal
        title={t("playground:statusBar.storageTitle", "Offline Workspace Cache")}
        open={storageModalOpen}
        onCancel={() => setStorageModalOpen(false)}
        footer={null}
        width={480}
        destroyOnHidden
      >
        <p className="mb-3 text-xs text-text-muted">
          {t(
            "playground:statusBar.storageHint",
            "Connected workspaces sync to the server automatically. Cached browser snapshots are kept for offline resilience; the active workspace cannot be cleared here."
          )}
        </p>
        {storageItems.length === 0 ? (
          <p className="py-4 text-center text-sm text-text-muted">
            {t("playground:statusBar.noStorageItems", "No cached workspace snapshots found.")}
          </p>
        ) : (
          <div className="space-y-1">
            {storageItems.map((item) => (
              <div
                key={item.key}
                className="flex items-center justify-between rounded-md border border-border px-3 py-2"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate text-sm font-medium text-text">
                      {item.label}
                    </span>
                    {item.isActive && (
                      <span className="rounded bg-primary/10 px-1.5 py-0.5 text-[10px] font-medium text-primary">
                        {t("playground:statusBar.activeBadge", "Active")}
                      </span>
                    )}
                  </div>
                  <div className="text-xs text-text-muted">
                    {(item.bytes / 1024).toFixed(1)} KB
                  </div>
                </div>
                <Tooltip
                  title={
                    item.isActive
                      ? t(
                          "playground:statusBar.cannotDeleteActive",
                          "Switch to another workspace before clearing this cache"
                        )
                      : t("playground:statusBar.clearCache", "Clear local cache")
                  }
                >
                  <span>
                    <Button
                      type="text"
                      size="small"
                      danger
                      disabled={item.isActive}
                      icon={<Trash2 className="h-3.5 w-3.5" />}
                      onClick={() => handleConfirmDeleteStorageItem(item)}
                      aria-label={t(
                        "playground:statusBar.clearCacheFor",
                        "Clear local cache for {{name}}",
                        { name: item.label }
                      )}
                    />
                  </span>
                </Tooltip>
              </div>
            ))}
          </div>
        )}
      </Modal>
    </footer>
  )
}
