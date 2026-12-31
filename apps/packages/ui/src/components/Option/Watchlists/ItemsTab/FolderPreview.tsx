import React, { useCallback, useContext, useLayoutEffect, useRef, useState } from "react"
import { Button, message } from "antd"
import { useTranslation } from "react-i18next"
import { folderOperation, revokeFolderProcessing } from "@/services/smart-folders"
import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import { createSafeStorage } from "@/utils/safe-storage"
import { useWatchlistsOwnerSignal } from "../shared/WatchlistsOwnerBoundary"
import type { FolderOperation, Preview } from "@/types/smart-folders"

type StopRequest = { action: "cancel" | "revoke"; uid: string }
const Cleanup = React.createContext<{
  stop: (request: StopRequest) => void
  failures: StopRequest[]
} | null>(null)

const terminal = (operation: FolderOperation) => ["completed", "failed", "cancelled"].includes(operation.state)

const connectionScope = async () => {
  const config = await createSafeStorage().get<TldwConfig>("tldwConfig")
  return buildChatSurfaceScopeKeyFromConfig(config)
}

/** Keep failures actionable after the editor closes, within the reader's owner boundary. */
export const PreviewCleanup = ({ children }: { children: React.ReactNode }) => {
  const { t } = useTranslation("watchlists")
  const translate = useRef(t)
  useLayoutEffect(() => { translate.current = t }, [t])
  const [failures, setFailures] = useState<StopRequest[]>([])
  const owner = useWatchlistsOwnerSignal()
  const mounted = useRef(true)
  const initial = useRef<Promise<string | undefined>>()
  useLayoutEffect(() => {
    mounted.current = true
    initial.current = connectionScope().catch(() => undefined)
    return () => { mounted.current = false }
  }, [])
  const stop = useCallback(async (request: StopRequest) => {
    if (owner.aborted) return
    const { action, uid } = request
    try {
      // Once the workspace has unmounted its owner watcher may have gone away too.
      if (!mounted.current && (await initial.current !== await connectionScope() || owner.aborted)) return
      if (action === "revoke") await revokeFolderProcessing(uid, owner)
      else {
        const operation = await folderOperation(uid, "cancel", owner)
        if (operation.operation_uid !== uid || !terminal(operation)) throw new Error("preview_still_running")
      }
      setFailures((items) => items.filter((item) => item !== request))
    } catch {
      if (owner.aborted) return
      if (mounted.current) setFailures((items) => items.includes(request) ? items : [...items, request])
      else void message.error(translate.current("watchlists:semantic.cancelFailed", "Could not confirm that the previous preview stopped."))
    }
  }, [owner])
  return <Cleanup.Provider value={{ stop, failures }}>{children}</Cleanup.Provider>
}

export const PreviewCleanupErrors = () => {
  const { t } = useTranslation("watchlists")
  const { failures, stop } = useContext(Cleanup)!
  return <>{failures.map((request) => (
    <div key={request.action + request.uid} role="alert" className="flex flex-wrap items-center gap-2 text-sm">
      {request.action === "cancel"
        ? t("watchlists:semantic.cancelFailed", "Could not confirm that the previous preview stopped.")
        : t("watchlists:semantic.revokePreviewFailed", "Could not revoke the previous preview’s remote permission.")}
      <Button size="small" onClick={() => stop(request)}>{request.action === "cancel"
        ? t("watchlists:semantic.retryCancel", "Retry cancellation")
        : t("watchlists:semantic.retryRevoke", "Retry revocation")}</Button>
    </div>
  ))}</>
}

export const usePreviewCleanup = () => useContext(Cleanup)!.stop

/** Track the grant before dispatch and the operation once accepted, including late responses. */
export const useFolderPreview = () => {
  const stop = usePreviewCleanup()
  const owner = useWatchlistsOwnerSignal()
  const active = useRef<{ grant?: string; uid?: string }>()
  const discard = useCallback(() => {
    const prior = active.current
    active.current = undefined
    if (prior?.grant) stop({ action: "revoke", uid: prior.grant })
    if (prior?.uid) stop({ action: "cancel", uid: prior.uid })
  }, [stop])
  useLayoutEffect(() => discard, [discard])

  const start = async <T extends Preview | FolderOperation,>(grant: string | undefined, send: (ownerSignal: AbortSignal) => Promise<T>) => {
    discard()
    if (owner.aborted) return
    const pending: { grant?: string; uid?: string } = { grant }
    active.current = pending
    try {
      // Do not drop the operation ID just because the editor closes while the server is accepting it.
      const result = await send(owner)
      const uid = result.operation_uid
      const running = !("state" in result) || !terminal(result)
      if (active.current !== pending) {
        if (uid && running) stop({ action: "cancel", uid })
        return
      }
      if (uid && running) pending.uid = uid
      else active.current = undefined
      return result
    } catch (cause) {
      if (active.current === pending) discard()
      throw cause
    }
  }
  const observed = useCallback((operation: FolderOperation) => {
    if (active.current?.uid === operation.operation_uid && terminal(operation)) active.current = undefined
  }, [])
  return { start, discard, observed }
}
