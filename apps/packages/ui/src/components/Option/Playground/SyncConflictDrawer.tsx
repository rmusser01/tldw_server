import React from "react"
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

export const SyncConflictDrawer: React.FC<SyncConflictDrawerProps> = ({
  open,
  conflicts,
  resolvingId,
  errorMessage,
  onResolve,
  onClose
}) => {
  React.useEffect(() => {
    if (!open) return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        onClose()
      }
    }
    window.addEventListener("keydown", handleKeyDown)
    return () => {
      window.removeEventListener("keydown", handleKeyDown)
    }
  }, [open, onClose])

  if (!open) return null

  const unresolved = conflicts.filter((c) => c.status === "unresolved")

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        aria-hidden="true"
        data-testid="sync-conflict-backdrop"
        onClick={onClose}
        className="fixed inset-0 bg-black/40"
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Sync conflict resolution"
        className="relative z-10 flex h-full w-full max-w-md flex-col border-l border-border bg-surface text-text shadow-xl"
      >
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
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
            onClick={onClose}
            className="rounded-md border border-border bg-surface2 px-2.5 py-1 text-xs font-medium text-text hover:bg-surface"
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
                  <div className="flex items-center justify-between gap-2 text-xs">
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
                      onClick={() => onResolve(conflict.conflictId, "duplicate_rename")}
                      className="rounded-md bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
                    >
                      Keep Both
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onResolve(conflict.conflictId, "overwrite")}
                      className="rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2 disabled:opacity-50"
                    >
                      Use Mine
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onResolve(conflict.conflictId, "skip")}
                      className="rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text-muted hover:text-text disabled:opacity-50"
                    >
                      Keep Server
                    </button>
                  </div>
                </div>
              )
            })
          )}
        </div>
      </aside>
    </div>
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

  const [open, setOpen] = React.useState(false)
  const [conflicts, setConflicts] = React.useState<SyncConflictRow[]>([])
  const [resolvingId, setResolvingId] = React.useState<string | null>(null)
  const [resolveError, setResolveError] = React.useState<string | null>(null)
  const clientRef = React.useRef<{
    scopeKey: string
    client: ChatSyncV2Client
  } | null>(null)

  React.useEffect(() => {
    // Reset all UI and client state immediately on account/config switch so
    // conflicts from a previous account can never render or resolve under a new scope.
    setOpen(false)
    setConflicts([])
    setResolvingId(null)
    setResolveError(null)
    clientRef.current = null
  }, [activeScopeKey])

  const loadConflicts = React.useCallback(async () => {
    if (!activeScopeKey) {
      setConflicts([])
      return
    }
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
      if (!activeScopeKey) return
      void loadConflicts()
      setOpen(true)
    }
    window.addEventListener(SYNC_CONFLICTS_UPDATED_EVENT, handleUpdated)
    window.addEventListener(OPEN_SYNC_CONFLICTS_EVENT, handleOpen)
    return () => {
      window.removeEventListener(SYNC_CONFLICTS_UPDATED_EVENT, handleUpdated)
      window.removeEventListener(OPEN_SYNC_CONFLICTS_EVENT, handleOpen)
    }
  }, [activeScopeKey, loadConflicts])

  const handleResolve = React.useCallback(
    async (conflictId: string, action: SyncH4ConflictAction) => {
      if (!activeScopeKey) return
      setResolvingId(conflictId)
      setResolveError(null)
      try {
        if (
          !clientRef.current ||
          clientRef.current.scopeKey !== activeScopeKey
        ) {
          clientRef.current = {
            scopeKey: activeScopeKey,
            client: new ChatSyncV2Client({ scopeKey: activeScopeKey })
          }
        }
        await clientRef.current.client.resolveConflict(conflictId, action)
        await loadConflicts()
      } catch (error) {
        const message =
          error instanceof Error && error.message.trim()
            ? error.message
            : "Could not resolve sync conflict. Please try again."
        setResolveError(message)
      } finally {
        setResolvingId(null)
      }
    },
    [activeScopeKey, loadConflicts]
  )

  if (!activeScopeKey || (!open && conflicts.length === 0)) return null

  return (
    <>
      {!open && conflicts.length > 0 && (
        <button
          type="button"
          data-testid="sync-conflicts-trigger"
          onClick={() => setOpen(true)}
          className="fixed bottom-4 right-4 z-40 rounded-full border border-warn/40 bg-surface px-3 py-1.5 text-xs font-medium text-text shadow-md hover:bg-surface2"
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
