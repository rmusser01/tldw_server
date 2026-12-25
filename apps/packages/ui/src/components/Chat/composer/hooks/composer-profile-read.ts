import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { resolveServicePromptScope } from "@/services/service-prompts"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { ProfilePreferences } from "@/services/tldw/profile-preferences-read"

/**
 * One profile read for the chat composer's saved preferences (XP-16).
 *
 * The composer mounts useComposerEnabledPreference and
 * useComposerVariantPreference together, and each read
 * GET /api/v1/users/me/profile?sections=preferences on mount, so every chat
 * load read the (slow) profile twice. A read that starts while another is
 * still pending now shares it.
 *
 * The read is made for the account the composer verifies first, through the
 * owner-scoped read the default Character also uses, so on /chat the two
 * share one request (`tldwClient.getProfilePreferences`).
 *
 * Nothing is kept once the read settles. A pending read is not shared after
 * the account or server changes, or after a composer preference is changed,
 * so a later composer never sees an older answer. When the surface becomes
 * active again (TASK-15856) the readers start, and share, a fresh read.
 */
type ProfileWithPreferences = ProfilePreferences

let pendingRead: { promise: Promise<ProfileWithPreferences>; onActivation: boolean } | null = null
let stopWatchingAccount: (() => void) | null = null

/** Stop sharing the pending read; the next caller starts a fresh one. */
export const forgetPendingComposerProfileRead = (): void => {
  pendingRead = null
}

const watchAccountOnce = () => {
  if (stopWatchingAccount) return
  stopWatchingAccount = watchChatAccountChanges((invalidated) => {
    if (invalidated) forgetPendingComposerProfileRead()
  })
}

export const readComposerProfilePreferences =
  (onActivation = false): Promise<ProfileWithPreferences> => {
    watchAccountOnce()
    // Returning to a surface may follow a change in a different storage origin.
    // All mounted readers on that activation share a fresh profile snapshot.
    if (pendingRead && (!onActivation || pendingRead.onActivation)) return pendingRead.promise
    const request = (async (): Promise<ProfileWithPreferences> =>
      await tldwClient.getProfilePreferences({
        requestScope: await resolveServicePromptScope(),
        // The shared read behind this one must be fresh too, or an activation
        // could still be handed the answer from before it.
        fresh: onActivation,
      }))()
    const read = request.finally(() => {
      if (pendingRead?.promise === read) pendingRead = null
    })
    pendingRead = { promise: read, onActivation }
    return read
  }

const hot = (
  import.meta as { hot?: { dispose: (callback: () => void) => void } }
).hot
hot?.dispose(() => {
  stopWatchingAccount?.()
  stopWatchingAccount = null
  pendingRead = null
})
