import React from "react"
import { wrapTabAtDialogEdges } from "@/components/Common/dialog-tab-wrap"
import { COMPOSER_TOOLBAR_TOKENS } from "@/components/Chat/composer/composer-toolbar-tokens"
import { useTranslation } from "react-i18next"
import { describeChatSyncConflictError } from "@/utils/server-error-message"
import { sha256 } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"
import { db } from "@/db/dexie/schema"
import type { SyncConflictRow } from "@/db/dexie/types"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import {
  ChatSyncV2Client,
  SYNC_CONFLICTS_UPDATED_EVENT,
  type SyncH4ConflictAction
} from "@/services/sync-v2/client"

export const OPEN_SYNC_CONFLICTS_EVENT = "tldw:open-sync-conflicts"

export interface SyncConflictDrawerProps {
  open: boolean
  conflicts: SyncConflictRow[]
  resolvingId?: string | null
  errorMessage?: string | null
  onResolve: (conflictId: string, action: SyncH4ConflictAction) => void
  onClose: () => void
}

const extractPrincipalHint = (accessToken?: string | null): string => {
  if (!accessToken || typeof accessToken !== "string") return ""
  const trimmed = accessToken.trim()
  if (!trimmed) return ""
  const parts = trimmed.split(".")
  if (parts.length === 3) {
    try {
      const normalized = parts[1].replace(/-/g, "+").replace(/_/g, "/")
      const padded = normalized + "=".repeat((4 - (normalized.length % 4)) % 4)
      const decoded = JSON.parse(atob(padded)) as Record<string, unknown>
      const sub =
        decoded.sub ?? decoded.user_id ?? decoded.uid ?? decoded.username
      if (typeof sub === "string" && sub.trim().length > 0) {
        return `jwt:${sub.trim()}`
      }
      if (typeof sub === "number" && Number.isFinite(sub)) {
        return `jwt:${String(sub)}`
      }
    } catch {
      // Fall back to opaque hash below.
    }
  }
  return `opaque:${bytesToHex(sha256(utf8ToBytes(trimmed))).slice(0, 16)}`
}

export const deriveSyncScopeKey = (config?: {
  serverUrl?: string | null
  authMode?: string | null
  apiKey?: string | null
  accessToken?: string | null
  orgId?: string | number | null
} | null): string | null => {
  const serverUrl =
    typeof config?.serverUrl === "string" ? config.serverUrl.trim() : ""
  if (!serverUrl) return null
  const authMode = typeof config?.authMode === "string" ? config.authMode.trim() : ""
  const apiKeyHash =
    typeof config?.apiKey === "string" && config.apiKey.trim().length > 0
      ? bytesToHex(sha256(utf8ToBytes(config.apiKey.trim()))).slice(0, 16)
      : ""
  const principal = extractPrincipalHint(config?.accessToken)
  const orgId = config?.orgId != null ? String(config.orgId) : ""
  const raw = JSON.stringify([serverUrl, authMode, apiKeyHash, principal, orgId])
  return `sync:${bytesToHex(sha256(utf8ToBytes(raw))).slice(0, 32)}`
}

const previewText = (payload: Record<string, unknown>): string => {
  if (typeof payload.content === "string") return payload.content
  if (typeof payload.title === "string") return payload.title
  return JSON.stringify(payload, null, 2)
}

const controlClass = `${COMPOSER_TOOLBAR_TOKENS.textControl} max-w-full [overflow-wrap:anywhere] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus`

export const SyncConflictDrawer: React.FC<SyncConflictDrawerProps> = ({
  open,
  conflicts,
  resolvingId,
  errorMessage,
  onResolve,
  onClose
}) => {
  const dialogRef = React.useRef<HTMLDialogElement>(null)
  const closeRef = React.useRef<HTMLButtonElement>(null)

  React.useLayoutEffect(() => {
    const dialog = dialogRef.current
    if (!open || !dialog) return
    if (dialog.showModal) dialog.showModal()
    else dialog.open = true
    closeRef.current?.focus()
    return () => dialog.close?.()
  }, [open])

  const resolve = (id: string, action: SyncH4ConflictAction) => {
    // Resolution disables the focused control and can remove its whole row.
    closeRef.current?.focus()
    onResolve(id, action)
  }

  if (!open) return null

  const unresolved = conflicts.filter((c) => c.status === "unresolved")

  return (
    <dialog
      ref={dialogRef}
      aria-modal="true"
      aria-label="Sync conflict resolution"
      onKeyDown={wrapTabAtDialogEdges}
      onCancel={(event) => {
        event.preventDefault()
        onClose()
      }}
      className="fixed inset-0 z-50 m-0 h-full max-h-none w-full max-w-none bg-transparent p-0 open:flex open:justify-end backdrop:bg-transparent"
    >
      <div
        aria-hidden="true"
        data-testid="sync-conflict-backdrop"
        onClick={onClose}
        className="fixed inset-0 bg-black/40"
      />
      <div
        className="relative z-10 flex h-full w-full min-w-0 max-w-md flex-col [overflow-wrap:anywhere] border-l border-border bg-surface text-text shadow-xl"
      >
        <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-text">
              Sync Conflicts ({unresolved.length})
            </h2>
            <p className="text-xs text-text-muted">
              Concurrent edits were preserved without silent overwrite.
            </p>
          </div>
          <button
            type="button"
            ref={closeRef}
            onClick={onClose}
            className={`${controlClass} border border-border bg-surface2 text-text hover:bg-surface shrink-0`}
          >
            Close
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          {errorMessage && (
            <div
              role="alert"
              className="rounded-lg border border-danger/40 bg-danger/10 p-2.5 text-xs text-danger"
            >
              {errorMessage}
            </div>
          )}
          {unresolved.length === 0 ? (
            <p className="rounded-lg border border-border bg-surface2 p-3 text-xs text-text-muted">
              All sync conflicts are resolved.
            </p>
          ) : (
            unresolved.map((conflict) => {
              const busy = resolvingId === conflict.conflictId
              return (
                <div
                  key={conflict.conflictId}
                  className="space-y-2.5 rounded-xl border border-border bg-surface2 p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-text">
                      {conflict.domain} · {conflict.objectId.slice(0, 12)}
                    </span>
                    <span className="rounded bg-surface px-1.5 py-0.5 text-caption text-text-muted">
                      Server rev {conflict.serverRevision}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 gap-2 text-xs">
                    <div className="rounded-lg border border-border bg-surface p-2">
                      <div className="mb-1 text-caption font-medium text-text-muted">
                        This device
                      </div>
                      <pre className="max-h-24 overflow-auto whitespace-pre-wrap break-words font-sans text-text">
                        {previewText(conflict.localPayload)}
                      </pre>
                    </div>
                    <div className="rounded-lg border border-border bg-surface p-2">
                      <div className="mb-1 text-caption font-medium text-text-muted">
                        Server copy
                      </div>
                      <pre className="max-h-24 overflow-auto whitespace-pre-wrap break-words font-sans text-text">
                        {previewText(conflict.remotePayload)}
                      </pre>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => resolve(conflict.conflictId, "duplicate_rename")}
                      className={`${controlClass} bg-primary text-primary-foreground hover:opacity-90 disabled:opacity-50`}
                    >
                      Keep Both
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => resolve(conflict.conflictId, "overwrite")}
                      className={`${controlClass} border border-border bg-surface text-text hover:bg-surface2 disabled:opacity-50`}
                    >
                      Use Mine
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => resolve(conflict.conflictId, "skip")}
                      className={`${controlClass} border border-border bg-surface text-text-muted hover:text-text disabled:opacity-50`}
                    >
                      Keep Server
                    </button>
                  </div>
                </div>
              )
            })
          )}
        </div>
      </div>
    </dialog>
  )
}

export interface ConnectedSyncConflictDrawerProps {
  scopeKey?: string | null
}

/**
 * Self-contained chat-surface host for SyncConflictDrawer.
 * Renders zero DOM when no unresolved conflicts exist (calm default mode)
 * and surfaces a compact pill + drawer scoped strictly to the active account
 * whenever Sync v2 records a CAS conflict.
 */
export const ConnectedSyncConflictDrawer: React.FC<
  ConnectedSyncConflictDrawerProps
> = ({ scopeKey: explicitScopeKey }) => {
  const { config } = useCanonicalConnectionConfig()
  const activeScopeKey = React.useMemo(
    () =>
      explicitScopeKey !== undefined
        ? explicitScopeKey
        : deriveSyncScopeKey(config),
    [config, explicitScopeKey]
  )

  // Retire pending reads and resolution feedback together when the account changes.
  return activeScopeKey ? <ScopedSyncConflicts key={activeScopeKey} activeScopeKey={activeScopeKey} /> : null
}

const ScopedSyncConflicts = ({ activeScopeKey }: { activeScopeKey: string }) => {
  const { t } = useTranslation("common")
  const [open, setOpen] = React.useState(false)
  const [conflicts, setConflicts] = React.useState<SyncConflictRow[]>([])
  const [resolvingId, setResolvingId] = React.useState<string | null>(null)
  const [resolveError, setResolveError] = React.useState<string | null>(null)
  const [client] = React.useState(() => new ChatSyncV2Client({ scopeKey: activeScopeKey }))

  const triggerRef = React.useRef<HTMLButtonElement>(null)
  const wasOpen = React.useRef(false)
  React.useLayoutEffect(() => {
    if (wasOpen.current && !open && document.activeElement === document.body) {
      const target = triggerRef.current ?? document.getElementById("main-content")
      target?.focus()
    }
    wasOpen.current = open
  }, [open])

  const loadConflicts = React.useCallback(async () => {
    try {
      let rows: SyncConflictRow[] = []
      if (typeof db.syncConflicts?.where === "function") {
        rows = await db.syncConflicts
          .where("scopeKey")
          .equals(activeScopeKey)
          .toArray()
      } else if (typeof db.syncConflicts?.toArray === "function") {
        rows = await db.syncConflicts.toArray()
      } else {
        return
      }
      setConflicts(
        rows.filter(
          (r) => r.scopeKey === activeScopeKey && r.status === "unresolved"
        )
      )
    } catch {
      // IndexedDB unavailable in non-browser/test environments
    }
  }, [activeScopeKey])

  React.useEffect(() => {
    void loadConflicts()
    const handleUpdated = () => {
      void loadConflicts()
    }
    const handleOpen = () => {
      void loadConflicts()
      setOpen(true)
    }
    window.addEventListener(SYNC_CONFLICTS_UPDATED_EVENT, handleUpdated)
    window.addEventListener(OPEN_SYNC_CONFLICTS_EVENT, handleOpen)
    return () => {
      window.removeEventListener(SYNC_CONFLICTS_UPDATED_EVENT, handleUpdated)
      window.removeEventListener(OPEN_SYNC_CONFLICTS_EVENT, handleOpen)
    }
  }, [loadConflicts])

  const handleResolve = React.useCallback(
    async (conflictId: string, action: SyncH4ConflictAction) => {
      setResolvingId(conflictId)
      setResolveError(null)
      try {
        await client.resolveConflict(conflictId, action)
        await loadConflicts()
      } catch (error) {
        setResolveError(describeChatSyncConflictError(error, t))
      } finally {
        setResolvingId(null)
      }
    },
    [client, loadConflicts, t]
  )

  if (!open && conflicts.length === 0) return null

  return (
    <>
      {!open && conflicts.length > 0 && (
        <button
          type="button"
          ref={triggerRef}
          aria-haspopup="dialog"
          data-testid="sync-conflicts-trigger"
          onClick={() => setOpen(true)}
          className={`${controlClass} fixed bottom-4 right-4 z-40 border border-warn/40 bg-surface text-text shadow-md hover:bg-surface2 max-w-[calc(100%-2rem)]`}
        >
          Sync conflicts ({conflicts.length})
        </button>
      )}
      <SyncConflictDrawer
        open={open}
        conflicts={conflicts}
        resolvingId={resolvingId}
        errorMessage={resolveError}
        onResolve={(id, action) => {
          void handleResolve(id, action)
        }}
        onClose={() => setOpen(false)}
      />
    </>
  )
}
