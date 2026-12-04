import { browser } from "./wxt-browser"

export type SerdeOptions = {
  serializer?: (value: unknown) => string
  deserializer?: (value: unknown) => unknown
}

export type StorageOptions = {
  area?: "local" | "sync" | "session"
  key?: string
  serde?: SerdeOptions
}

type StorageChange = {
  oldValue?: unknown
  newValue?: unknown
}

type WatchCallback = (change: StorageChange) => void

type StorageBackend = {
  getItem: (key: string) => string | null
  setItem: (key: string, value: string) => void
  removeItem: (key: string) => void
  clear: () => void
  key: (index: number) => string | null
  length: number
}

const createMemoryStorage = (): StorageBackend => {
  const map = new Map<string, string>()
  return {
    getItem: (key) => (map.has(key) ? map.get(key)! : null),
    setItem: (key, value) => {
      map.set(key, value)
    },
    removeItem: (key) => {
      map.delete(key)
    },
    clear: () => {
      map.clear()
    },
    key: (index) => Array.from(map.keys())[index] ?? null,
    get length() {
      return map.size
    }
  }
}

const sessionFallbackMemoryStorage = createMemoryStorage()

const getBackend = (
  area: StorageOptions["area"]
): { backend: StorageBackend; persistent: boolean } => {
  if (typeof window !== "undefined") {
    if (area === "session") {
      try {
        if (window.sessionStorage) {
          return { backend: window.sessionStorage, persistent: false }
        }
      } catch {
        // Fall back to shared in-memory session storage below.
      }
      return { backend: sessionFallbackMemoryStorage, persistent: false }
    }
    try {
      if (window.localStorage) {
        return { backend: window.localStorage, persistent: true }
      }
    } catch {
      // Fall through to isolated memory storage.
    }
  }
  return {
    backend:
      area === "session" ? sessionFallbackMemoryStorage : createMemoryStorage(),
    persistent: false
  }
}

const defaultSerde: Required<SerdeOptions> = {
  serializer: (value) => JSON.stringify(value),
  deserializer: (value) => {
    if (typeof value !== "string") return value
    try {
      return JSON.parse(value)
    } catch {
      return value
    }
  }
}

// Module-level (shared) watch registry keyed by the *scoped* storage key so
// that every Storage instance — and every React `useStorage` hook — that
// watches the same key is notified when any instance writes it. Previously
// watchers lived per-instance, so two components on the same key desynced and
// changes only applied after a full page reload (H10).
const globalWatchers = new Map<string, Set<WatchCallback>>()
const sessionWatchers = new Map<string, Set<WatchCallback>>()

const subscribeGlobal = (
  storageKey: string,
  cb: WatchCallback,
  registry = globalWatchers
): (() => void) => {
  let set = registry.get(storageKey)
  if (!set) {
    set = new Set()
    registry.set(storageKey, set)
  }
  set.add(cb)
  return () => {
    const current = registry.get(storageKey)
    if (!current) return
    current.delete(cb)
    if (current.size === 0) registry.delete(storageKey)
  }
}

const notifyGlobal = (storageKey: string, change: StorageChange, registry = globalWatchers) => {
  const set = registry.get(storageKey)
  if (!set) return
  set.forEach((cb) => {
    try {
      cb(change)
    } catch (err) {
      // A misbehaving watch callback must not break sibling watchers or the
      // write that triggered the notification — but the failure must not be
      // silently swallowed either, or watcher-callback bugs become invisible.
      console.error("[plasmo-storage] watch callback threw", err)
    }
  })
}

// Cross-tab propagation: the browser `storage` event fires in *other* tabs
// (never the tab that made the change), so combined with notifyGlobal above we
// cover both same-tab-cross-instance and cross-tab updates.
if (typeof window !== "undefined") {
  // The WebUI Settings reset uses the WXT writer for the same local/sync backend.
  browser.storage.onChanged.addListener((changes, area) => {
    if (area !== "local" && area !== "sync") return
    for (const [key, change] of Object.entries(changes as Record<string, StorageChange>)) {
      const storedKey = area === "sync" ? `plasmo-sync:${key}` : key
      notifyGlobal(storedKey, change)
    }
  })
  window.addEventListener("storage", (event) => {
    if (event.storageArea && event.storageArea !== window.localStorage) return
    try {
      if (event.key === null) {
        // Browser clear events omit individual keys and can arrive after a later write.
        for (const key of globalWatchers.keys()) {
          const current = window.localStorage.getItem(key)
          notifyGlobal(key, { newValue: current === null ? undefined : defaultSerde.deserializer(current) })
        }
        return
      }
      if (!globalWatchers.has(event.key)) return
      // A foreign tab or external script can write an arbitrary, non-JSON
      // value to a watched key. Deserialization + watcher dispatch must never
      // throw out of the window `storage` handler (an uncaught error there is
      // globally unhandled), so guard the whole body defensively.
      notifyGlobal(event.key, {
        oldValue:
          event.oldValue == null
            ? undefined
            : defaultSerde.deserializer(event.oldValue),
        newValue:
          event.newValue == null
            ? undefined
            : defaultSerde.deserializer(event.newValue)
      })
    } catch (err) {
      console.error("[plasmo-storage] failed to process storage event", err)
    }
  })
}

export class Storage {
  private readonly persistentBackend: boolean

  /** Whether this instance selected durable storage; fallback instances stay volatile. */
  get hasPersistentBackend(): boolean {
    return this.persistentBackend
  }

  private backend: StorageBackend
  private serde: Required<SerdeOptions>
  readonly area: StorageOptions["area"]
  private watchers = new Map<string, Set<WatchCallback>>()

  private get watchRegistry() {
    return this.area === "session" ? sessionWatchers : globalWatchers
  }

  constructor(options: StorageOptions = {}) {
    this.area = options.area || "local"
    const selected = getBackend(this.area)
    this.backend = selected.backend
    this.persistentBackend = selected.persistent
    this.serde = {
      ...defaultSerde,
      ...(options.serde || {})
    }
  }

  private storageKey(key: string): string {
    if (this.area === "local" || this.area === "session") return key
    return `plasmo-${this.area}:${key}`
  }

  private unscopedKey(key: string): string | null {
    if (this.area === "session") return key
    if (this.area === "local") {
      return key.startsWith("plasmo-sync:") || key.startsWith("plasmo-session:")
        ? null
        : key
    }

    const prefix = `plasmo-${this.area}:`
    return key.startsWith(prefix) ? key.slice(prefix.length) : null
  }

  async get<T = unknown>(key: string): Promise<T | undefined> {
    const raw = this.backend.getItem(this.storageKey(key))
    if (raw == null) return undefined
    return this.serde.deserializer(raw) as T
  }

  async getAll(): Promise<Record<string, unknown>> {
    const entries: Record<string, unknown> = {}
    for (let i = 0; i < this.backend.length; i += 1) {
      const storedKey = this.backend.key(i)
      if (!storedKey) continue
      const key = this.unscopedKey(storedKey)
      if (!key) continue
      entries[key] = this.serde.deserializer(this.backend.getItem(storedKey))
    }
    return entries
  }

  async set<T = unknown>(key: string, value: T): Promise<void> {
    const prev = await this.get(key)
    this.backend.setItem(this.storageKey(key), this.serde.serializer(value))
    this.emitWatch(key, { oldValue: prev, newValue: value })
  }

  async remove(key: string): Promise<void> {
    const prev = await this.get(key)
    this.backend.removeItem(this.storageKey(key))
    this.emitWatch(key, { oldValue: prev, newValue: undefined })
  }

  async removeMany(keys: string[]): Promise<void> {
    await Promise.all(keys.map((key) => this.remove(key)))
  }

  async clear(): Promise<void> {
    const keys: string[] = []
    for (let i = 0; i < this.backend.length; i += 1) {
      const storedKey = this.backend.key(i)
      if (storedKey !== null && this.unscopedKey(storedKey) !== null) {
        keys.push(storedKey)
      }
    }
    for (const key of keys) {
      const raw = this.watchRegistry.has(key) ? this.backend.getItem(key) : null
      this.backend.removeItem(key)
      if (raw !== null) {
        notifyGlobal(key, { oldValue: defaultSerde.deserializer(raw), newValue: undefined }, this.watchRegistry)
      }
    }
  }

  watch(map: Record<string, WatchCallback>): () => void {
    const entries = Object.entries(map)
    const unsubscribers = entries.map(([key, cb]) => {
      // Track per-instance for `unwatch()` compatibility ...
      if (!this.watchers.has(key)) {
        this.watchers.set(key, new Set())
      }
      this.watchers.get(key)!.add(cb)
      // ... and register on the shared, cross-instance registry.
      return subscribeGlobal(this.storageKey(key), cb, this.watchRegistry)
    })

    return () => {
      entries.forEach(([key, cb], index) => {
        const set = this.watchers.get(key)
        if (set) {
          set.delete(cb)
          if (set.size === 0) {
            this.watchers.delete(key)
          }
        }
        unsubscribers[index]()
      })
    }
  }

  unwatch(map: Record<string, WatchCallback>): void {
    Object.entries(map).forEach(([key, cb]) => {
      const set = this.watchers.get(key)
      if (set) {
        set.delete(cb)
        if (set.size === 0) {
          this.watchers.delete(key)
        }
      }
      const globalSet = this.watchRegistry.get(this.storageKey(key))
      if (globalSet) {
        globalSet.delete(cb)
        if (globalSet.size === 0) {
          this.watchRegistry.delete(this.storageKey(key))
        }
      }
    })
  }

  private emitWatch(key: string, change: StorageChange) {
    notifyGlobal(this.storageKey(key), change, this.watchRegistry)
  }
}
