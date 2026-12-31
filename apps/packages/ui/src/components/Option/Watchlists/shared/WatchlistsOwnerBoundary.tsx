import React, { createContext, useContext, useEffect, useRef, useState } from "react"
import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope"
import { useWatchlistsStore } from "@/store/watchlists"
import { createSafeStorage } from "@/utils/safe-storage"

const inWorkspace = createContext<AbortSignal | null>(null)

/** In-app navigation may still clean up the prior view. A connection change must fence its requests. */
export const useWatchlistsOwnerSignal = () => useContext(inWorkspace)!

// Storage events can contain untyped or malformed data. Never assume two invalid values share an owner.
const isOwnerConfig = (value: unknown): value is Parameters<typeof buildChatSurfaceScopeKeyFromConfig>[0] =>
  value == null || (typeof value === "object" && !Array.isArray(value) &&
    "serverUrl" in value && typeof value.serverUrl === "string" &&
    "authMode" in value && (value.authMode === "single-user" || value.authMode === "multi-user") &&
    (!("orgId" in value) || value.orgId === undefined || typeof value.orgId === "number") &&
    (!("accessToken" in value) || value.accessToken === undefined || typeof value.accessToken === "string") &&
    (!("apiKey" in value) || value.apiKey === undefined || typeof value.apiKey === "string"))

/** Standalone Collections actions use the same connection identity as the reader. */
export const watchReaderOwner = (onChange: () => void) => {
  const storage = createSafeStorage()
  const changes = {
    tldwConfig: ({ oldValue, newValue }: { oldValue?: unknown; newValue?: unknown }) => {
      if (!isOwnerConfig(oldValue) || !isOwnerConfig(newValue) ||
        buildChatSurfaceScopeKeyFromConfig(oldValue) !== buildChatSurfaceScopeKeyFromConfig(newValue)) onChange()
    }
  }
  storage.watch(changes)
  return () => { storage.unwatch(changes) }
}

/** Reset the store and discard open editors, selections and caches when the connection changes owner. */
export const WatchlistsOwnerBoundary = ({ children, onOwnerChange }: {
  children: React.ReactNode
  onOwnerChange?: () => void
}) => {
  const nested = useContext(inWorkspace)
  const [owner, setOwner] = useState(() => ({ generation: 0, controller: new AbortController() }))
  // Storage can notify twice before React commits the next owner.
  const latest = useRef(owner)
  const reset = useWatchlistsStore((state) => state.resetStore)
  useEffect(() => {
    if (nested) return
    return watchReaderOwner(() => {
      const previous = latest.current
      latest.current = { generation: previous.generation + 1, controller: new AbortController() }
      previous.controller.abort()
      reset()
      onOwnerChange?.()
      setOwner(latest.current)
    })
  }, [nested, reset, onOwnerChange])

  // ItemsTab also mounts independently in the admin reader.
  return nested ? <>{children}</> : (
    <inWorkspace.Provider key={owner.generation} value={owner.controller.signal}>{children}</inWorkspace.Provider>
  )
}
