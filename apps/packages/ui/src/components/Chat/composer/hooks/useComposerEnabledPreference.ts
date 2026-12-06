import React from "react"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import {
  forgetPendingComposerProfileRead,
  readComposerProfilePreferences,
} from "./composer-profile-read"

export const COMPOSER_ENABLED_PREFERENCE_KEY = "tldw:nextgenComposerEnabled"
const enabledChangedEvent = "tldw:composer-enabled-changed"
let pendingProfileWrites = 0

/**
 * Catalog key registered in `Config_Files/user_profile_catalog.yaml` —
 * `PATCH /api/v1/users/me/profile` accepts
 * `{ updates: [{ key, value }] }` and `GET /me/profile` returns
 * `{ preferences: { [key]: value } }`. Parallel to the variant key.
 */
export const COMPOSER_ENABLED_PROFILE_KEY = "preferences.ui.composer_enabled"

/**
 * Hook for the user's "enable new composer" toggle — controls whether
 * `<ChatComposer variant=...>` mounts on /chat and the extension
 * sidepanel.
 *
 * Storage layers (in order of authority on initial render):
 *   1. **`localStorage`** keyed by `tldw:nextgenComposerEnabled` — read
 *      synchronously so the first render's flag check is correct
 *      without a flicker of the wrong composer.
 *   2. **Server profile** via `GET /api/v1/users/me/profile`. Mounting or
 *      reactivating a surface applies the latest saved choice from other origins.
 *   3. Local notifications and browser storage events update mounted consumers.
 *
 * `setEnabled`:
 *   - Updates state synchronously.
 *   - Writes to `localStorage`.
 *   - Fires `PATCH /me/profile` with the new value (best-effort).
 */

const isBool = (value: unknown): value is boolean => typeof value === "boolean"

const readStored = (): boolean => {
  if (typeof window === "undefined") return false
  try {
    return (
      window.localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY) === "1"
    )
  } catch {
    return false
  }
}

const storeEnabled = (enabled: boolean) => {
  const value = enabled ? "1" : "0"
  try {
    if (window.localStorage.getItem(COMPOSER_ENABLED_PREFERENCE_KEY) !== value) {
      window.localStorage.setItem(COMPOSER_ENABLED_PREFERENCE_KEY, value)
    }
  } catch {
    // Mounted consumers still receive a session-only change if storage is unavailable.
  }
}

export interface UseComposerEnabledPreferenceOptions {
  /** Skip server fetch + PATCH. Useful for tests. Default false. */
  disableServerSync?: boolean
}

export type UseComposerEnabledPreferenceResult = [
  boolean,
  (next: boolean) => void,
]

export function useComposerEnabledPreference(
  options: UseComposerEnabledPreferenceOptions = {}
): UseComposerEnabledPreferenceResult {
  const disableServerSync = options.disableServerSync ?? false

  const [enabled, setEnabledState] = React.useState<boolean>(readStored)
  const localChangeVersionRef = React.useRef(0)

  React.useEffect(() => {
    if (disableServerSync || typeof window === "undefined") return
    let cancelled = false
    let latestRead = 0
    const hydrate = async (onActivation = false) => {
      // The profile can still hold the previous choice until the local PATCH settles.
      if (pendingProfileWrites > 0) return
      const read = ++latestRead
      const hydrateVersion = localChangeVersionRef.current
      try {
        const profile = await readComposerProfilePreferences(onActivation)
        if (cancelled || read !== latestRead || localChangeVersionRef.current !== hydrateVersion) return
        const serverValue = profile?.preferences?.[COMPOSER_ENABLED_PROFILE_KEY]
        if (!isBool(serverValue)) return
        setEnabledState(serverValue)
        storeEnabled(serverValue)
      } catch {
        // Offline / unauthenticated / single-user mode without profile API.
      }
    }
    const leave = () => {
      latestRead += 1
      forgetPendingComposerProfileRead()
    }
    const refreshIfVisible = () => {
      if (document.visibilityState === "visible") void hydrate(true)
      else leave()
    }
    void hydrate()
    window.addEventListener("focus", refreshIfVisible)
    window.addEventListener("blur", leave)
    document.addEventListener("visibilitychange", refreshIfVisible)
    return () => {
      cancelled = true
      window.removeEventListener("focus", refreshIfVisible)
      window.removeEventListener("blur", leave)
      document.removeEventListener("visibilitychange", refreshIfVisible)
    }
  }, [disableServerSync])

  React.useEffect(() => {
    if (typeof window === "undefined") return
    const accept = (next: boolean) => {
      localChangeVersionRef.current += 1
      setEnabledState(next)
    }
    const handler = (event: StorageEvent) => {
      if (event.key !== COMPOSER_ENABLED_PREFERENCE_KEY && event.key !== null) return
      if (event.storageArea && event.storageArea !== window.localStorage) return
      forgetPendingComposerProfileRead()
      accept(event.key === null ? readStored() : event.newValue === "1")
    }
    const local = (event: Event) => {
      const next = (event as CustomEvent<unknown>).detail
      if (isBool(next)) accept(next)
    }
    window.addEventListener(enabledChangedEvent, local)
    window.addEventListener("storage", handler)
    return () => {
      window.removeEventListener(enabledChangedEvent, local)
      window.removeEventListener("storage", handler)
    }
  }, [])

  const setEnabled = React.useCallback(
    (next: boolean) => {
      localChangeVersionRef.current += 1
      setEnabledState(next)
      if (typeof window !== "undefined") {
        storeEnabled(next)
        window.dispatchEvent(new CustomEvent(enabledChangedEvent, { detail: next }))
      }
      if (disableServerSync) return
      // A read started before or during the write may miss it, so neither
      // is shared with a composer that mounts later.
      forgetPendingComposerProfileRead()
      pendingProfileWrites += 1
      void tldwClient
        .updateCurrentUserProfile({
          updates: [{ key: COMPOSER_ENABLED_PROFILE_KEY, value: next }],
        })
        .catch(() => {
          /* ignore */
        })
        .finally(() => {
          pendingProfileWrites -= 1
          forgetPendingComposerProfileRead()
        })
    },
    [disableServerSync]
  )

  return [enabled, setEnabled]
}
