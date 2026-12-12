/**
 * Whether this account may read Notes, as the composer last learned it (W7-9b).
 *
 * The caller's capabilities (`/users/me/capabilities`) say nothing about
 * Notes, so, as on the Notes page (graph, attachments), a refusal (403) of the
 * picker's own Notes search answers for the whole account: "@" and /note stop
 * searching and say why, and the slash menu stops offering /note.
 *
 * Any account change forgets it. Access can also be granted without one (a
 * token refresh, or a re-login as the same user), so a refusal lapses after
 * NOTES_DENIAL_MS and the next search asks the server again.
 */
import React from "react"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"

/** How long one refusal stands before the picker asks the server again. */
export const NOTES_DENIAL_MS = 5 * 60 * 1000

let denied = false
let stopWatching: (() => void) | null = null
let lapse: ReturnType<typeof setTimeout> | null = null
const listeners = new Set<() => void>()

const setDenied = (next: boolean) => {
  if (denied === next) return
  denied = next
  stopWatching?.()
  if (lapse) clearTimeout(lapse)
  stopWatching = next
    ? watchChatAccountChanges((invalidated) => {
        if (invalidated) setDenied(false)
      })
    : null
  lapse = next ? setTimeout(() => setDenied(false), NOTES_DENIAL_MS) : null
  listeners.forEach((listener) => listener())
}

/**
 * Remembers a refused Notes search. Pass only failures of the picker's own
 * query (list or search): a refusal of one note doesn't speak for the
 * account. Any other failure leaves access as it was.
 */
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
