import React from "react"
import { db } from "@/db/dexie/schema"
import type { SyncConflictRow } from "@/db/dexie/types"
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
  onResolve: (conflictId: string, action: SyncH4ConflictAction) => void
  onClose: () => void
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
  onResolve,
  onClose
}) => {
  if (!open) return null

  const unresolved = conflicts.filter((c) => c.status === "unresolved")

  return (
    <aside
      role="dialog"
      aria-label="Sync conflict resolution"
      className="fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-border bg-surface text-text shadow-xl"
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
                  <span className="rounded bg-surface px-1.5 py-0.5 text-[11px] text-text-muted">
                    Server rev {conflict.serverRevision}
                  </span>
                </div>

                <div className="grid grid-cols-1 gap-2 text-xs">
                  <div className="rounded-lg border border-border bg-surface p-2">
                    <div className="mb-1 text-[11px] font-medium text-text-muted">
                      This device
                    </div>
                    <pre className="max-h-24 overflow-auto whitespace-pre-wrap break-words font-sans text-text">
                      {previewText(conflict.localPayload)}
                    </pre>
                  </div>
                  <div className="rounded-lg border border-border bg-surface p-2">
                    <div className="mb-1 text-[11px] font-medium text-text-muted">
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
  )
}

/**
 * Self-contained chat-surface host for SyncConflictDrawer.
 * Renders zero DOM when no unresolved conflicts exist (calm default mode)
 * and surfaces a compact pill + drawer whenever Sync v2 records a CAS conflict.
 */
export const ConnectedSyncConflictDrawer: React.FC = () => {
  const [open, setOpen] = React.useState(false)
  const [conflicts, setConflicts] = React.useState<SyncConflictRow[]>([])
  const [resolvingId, setResolvingId] = React.useState<string | null>(null)
  const clientRef = React.useRef<ChatSyncV2Client | null>(null)

  const loadConflicts = React.useCallback(async () => {
    try {
      if (typeof db.syncConflicts?.toArray !== "function") return
      const rows = await db.syncConflicts.toArray()
      setConflicts(rows.filter((r) => r.status === "unresolved"))
    } catch {
      // IndexedDB unavailable in non-browser/test environments
    }
  }, [])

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
      try {
        if (!clientRef.current) {
          clientRef.current = new ChatSyncV2Client()
        }
        await clientRef.current.resolveConflict(conflictId, action)
        await loadConflicts()
      } finally {
        setResolvingId(null)
      }
    },
    [loadConflicts]
  )

  if (!open && conflicts.length === 0) return null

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
        onResolve={(id, action) => {
          void handleResolve(id, action)
        }}
        onClose={() => setOpen(false)}
      />
    </>
  )
}
