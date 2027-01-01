import { useMemo, useRef, useState } from "react"
import { Storage } from "@plasmohq/storage"
import { useStorage } from "@plasmohq/storage/hook"
import { resolvePresetMap, type PresetMap } from "@/components/Common/QuickIngest/presets"

const key = "quickIngestPresetConfigs"
export const presetDefaults = resolvePresetMap()

async function withPresetWriteLock<T>(operation: () => Promise<T>): Promise<T> {
  if (navigator.locks?.request) {
    return navigator.locks.request(key, operation)
  }

  // Self-hosted HTTP pages may lack Web Locks. A read/write transaction on the
  // existing settings store also excludes writers in other tabs of this origin.
  const { db } = await import("@/db/dexie/schema")
  const { default: Dexie } = await import("dexie")
  return db.transaction("rw", db.userSettings, async () => {
    await db.userSettings.get(key)
    return Dexie.waitFor(operation(), Infinity)
  })
}

/** Keep typing responsive while extension storage commits changes asynchronously. */
export function useQuickIngestPresetSettings() {
  const [storage] = useState(() => new Storage())
  const [stored, , { isLoading, setRenderValue }] = useStorage<PresetMap>(
    { key, instance: storage },
    presetDefaults
  )
  const saved = useMemo(() => resolvePresetMap(stored), [stored])
  const [pending, setPending] = useState<PresetMap | null>(null)
  const latest = useRef<PresetMap | null>(null)
  const writes = useRef(Promise.resolve())

  function write(update: (map: PresetMap) => PresetMap) {
    const preview = update(latest.current ?? saved)
    latest.current = preview
    setPending(preview)

    // Preserve input order here and hold the cross-tab lock through the storage write.
    const commit = writes.current.then(() => withPresetWriteLock(async () => {
      const before = resolvePresetMap(await storage.get<PresetMap>(key))
      const after = update(before)
      await storage.set(key, after)
      setRenderValue(after)
      return before
    }))
    writes.current = commit.then(
      () => undefined,
      () => undefined
    )
    return commit.finally(() => {
      if (latest.current === preview) {
        latest.current = null
        setPending(null)
      }
    })
  }

  return { presets: pending ?? saved, isLoading, write }
}
