import { bgRequest } from "@/services/background-proxy"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
  requestScopeFields,
  servicePromptAuthorityKey,
  type ServicePromptRequestScope
} from "./domains/service-prompts"

/**
 * One owner-scoped read of the saved profile preferences (XP-16, #3101).
 *
 * /chat reads GET /api/v1/users/me/profile?sections=preferences for the
 * composer (its toggle and variant) and for the default Character. Both
 * read through here with the request scope they verified, so a read that
 * starts while another one for the same scope is pending shares it.
 *
 * Reads are keyed by the scope's credential-free authority (server, auth
 * mode and source, organization, user, single-user key scope), and every
 * read carries that scope's owner assertion, so different owners or scopes
 * never share a read.
 *
 * Each caller gets its own copy of the answer, so no caller can change the
 * preferences another is given (the answer is JSON, so it always copies).
 *
 * Nothing is kept once a read settles. A pending read is not shared after
 * the account or server changes, or after a profile preference is written.
 * A caller that must see changes made since a pending read began (the
 * composer when its surface becomes active again, TASK-15856) asks for a
 * fresh read; readers that start after it share that one.
 */
export type ProfilePreferences = {
  preferences?: Record<string, unknown> | null
} | null

const PROFILE_PREFERENCES_PATH = "/api/v1/users/me/profile?sections=preferences"

const pendingReads = new Map<string, Promise<ProfilePreferences>>()
let stopWatchingAccount: (() => void) | null = null

/** Stop sharing pending reads; the next caller starts a fresh one. */
export const forgetPendingProfilePreferenceReads = (): void => {
  pendingReads.clear()
}

const watchAccountOnce = () => {
  if (stopWatchingAccount) return
  stopWatchingAccount = watchChatAccountChanges((invalidated) => {
    if (invalidated) forgetPendingProfilePreferenceReads()
  })
}

const ownCopy = (profile: ProfilePreferences): ProfilePreferences =>
  structuredClone(profile)

export const readScopedProfilePreferences = (
  requestScope: ServicePromptRequestScope,
  options: { fresh?: boolean } = {}
): Promise<ProfilePreferences> => {
  watchAccountOnce()
  const key = servicePromptAuthorityKey(requestScope)
  const pending = options.fresh ? undefined : pendingReads.get(key)
  if (pending) return pending.then(ownCopy)
  let request: Promise<ProfilePreferences>
  try {
    request = bgRequest<ProfilePreferences>({
      path: PROFILE_PREFERENCES_PATH,
      method: "GET",
      ...requestScopeFields(requestScope)
    })
  } catch (error) {
    request = Promise.reject(error)
  }
  const read = request.finally(() => {
    if (pendingReads.get(key) === read) pendingReads.delete(key)
  })
  pendingReads.set(key, read)
  return read.then(ownCopy)
}

const hot = (
  import.meta as { hot?: { dispose: (callback: () => void) => void } }
).hot
hot?.dispose(() => {
  stopWatchingAccount?.()
  stopWatchingAccount = null
  pendingReads.clear()
})
