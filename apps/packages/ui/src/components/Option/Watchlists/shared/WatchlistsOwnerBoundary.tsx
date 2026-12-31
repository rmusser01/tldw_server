import React, { createContext, useContext, useEffect, useRef, useState } from "react"
import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import { useWatchlistsStore } from "@/store/watchlists"
import { createSafeStorage } from "@/utils/safe-storage"

const inWorkspace = createContext<AbortSignal | null>(null)

/** In-app navigation may still clean up the prior view. A connection change must fence its requests. */
export const useWatchlistsOwnerSignal = () => useContext(inWorkspace)!

/** Standalone Collections actions use the same connection identity as the reader. */
export const watchReaderOwner = (onChange: () => void) => {
  const storage = createSafeStorage()
  const changes = {
    tldwConfig: ({ oldValue, newValue }: { oldValue?: TldwConfig; newValue?: TldwConfig }) => {
      if (buildChatSurfaceScopeKeyFromConfig(oldValue) !== buildChatSurfaceScopeKeyFromConfig(newValue)) onChange()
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
  const owner = useRef(new AbortController())
  const reset = useWatchlistsStore((state) => state.resetStore)
  const [generation, setGeneration] = useState(0)
  useEffect(() => {
    if (nested) return
    return watchReaderOwner(() => {
      owner.current.abort()
      owner.current = new AbortController()
      reset()
      onOwnerChange?.()
      setGeneration((previous) => previous + 1)
    })
  }, [nested, reset, onOwnerChange])

  // ItemsTab also mounts independently in the admin reader.
  return nested ? <>{children}</> : (
    <inWorkspace.Provider key={generation} value={owner.current.signal}>{children}</inWorkspace.Provider>
  )
}
