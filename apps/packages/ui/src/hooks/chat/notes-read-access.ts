/**
 * Whether this account may read Notes, as the composer last learned it (W7-9b).
 *
 * The caller's capabilities (`/users/me/capabilities`) say nothing about
 * Notes, so, as on the Notes page (graph, attachments), one refusal (403)
 * answers for the whole account: "@" and /note stop searching and say why,
 * and the slash menu stops offering /note. Any account change forgets it.
 */
import React from "react"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"

let denied = false
let stopWatching: (() => void) | null = null
const listeners = new Set<() => void>()

const setDenied = (next: boolean) => {
  if (denied === next) return
  denied = next
  stopWatching?.()
  stopWatching = next
    ? watchChatAccountChanges((invalidated) => {
        if (invalidated) setDenied(false)
      })
    : null
  listeners.forEach((listener) => listener())
}

/** Remembers a refused Notes read; any other failure leaves access as it was. */
export const recordNotesReadFailure = (error: unknown) => {
  if (Number((error as { status?: unknown } | null)?.status) === 403) setDenied(true)
}

const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** False once this account was refused Notes, until the account changes. */
export const useNotesReadable = (): boolean =>
  !React.useSyncExternalStore(subscribe, () => denied, () => false)
