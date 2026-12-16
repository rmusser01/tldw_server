/**
 * The real conversation behind a side-panel tab, for the tab menu's Rename and
 * Delete (XS-07). A tab bound to a server chat is a view of that chat, so these
 * act on the server first and keep the local copy in step; a tab with only a
 * local history renames that history.
 */
import type { HistoryOperationOptions } from "@/db/dexie/history-selection"
import { runChatPersistenceTransaction } from "@/db/dexie/chat-persistence-transaction"
import type { ChatScope } from "@/types/chat-scope"
import { removeServerChatMirror } from "@/db/dexie/server-chat-mirror"
import { getTitleById, updateHistory } from "@/db/dexie/helpers"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { SidepanelChatTab } from "@/store/sidepanel-chat-tabs"

export const isSameTabConversation = (tab: SidepanelChatTab, current?: SidepanelChatTab): boolean =>
  current?.id === tab.id && current.serverChatId === tab.serverChatId && current.historyId === tab.historyId

/**
 * The full title of the conversation a tab shows, for a rename to start from:
 * its server chat's title, else its local history's title. A tab label is cut
 * to 40 characters for display, so it is only the caller's last resort, and
 * null means no full title is known.
 */
export async function readTabConversationTitle(
  tab: Pick<SidepanelChatTab, "historyId" | "serverChatId">,
  requestScope?: ServicePromptRequestScope
): Promise<string | null> {
  if (tab.serverChatId && requestScope) {
    try {
      const chat = await tldwClient.getChat(tab.serverChatId, { requestScope })
      if (chat?.title?.trim()) return chat.title
    } catch (error) {
      console.warn("[sidepanel] Could not read a chat's title from the server; using its local copy", error)
    }
  }
  if (tab.historyId) {
    try {
      const title = await getTitleById(tab.historyId)
      if (title?.trim()) return title
    } catch (error) {
      console.warn("[sidepanel] Could not read the local title of a chat", error)
    }
  }
  return null
}

/** Keep the server acknowledgement when updating its on-device copy fails. */
export async function renameTabConversation(
  tab: Pick<SidepanelChatTab, "historyId" | "serverChatId">,
  title: string,
  requestScope: ServicePromptRequestScope | undefined,
  isCurrent: () => boolean
): Promise<{ title: string; deviceCopyFailed: boolean } | null> {
  if (!isCurrent()) return null
  let resolvedTitle = title
  let deviceCopyFailed = false
  if (tab.serverChatId) {
    if (!requestScope) throw new Error("A server chat is renamed only for a verified account")
    const updated = await tldwClient.updateChat(tab.serverChatId, { title }, { requestScope })
    resolvedTitle = updated?.title || title
  }
  if (!isCurrent()) return null
  if (tab.historyId) {
    const historyId = tab.historyId
    try {
      const updated = await runChatPersistenceTransaction(
        undefined,
        () => updateHistory(historyId, resolvedTitle),
        undefined,
        isCurrent
      )
      if (updated === 0) throw new Error("Chat history is unavailable on this device")
    } catch (error) {
      if (!isCurrent()) return null
      if (!tab.serverChatId) throw error
      deviceCopyFailed = true
    }
  }
  return isCurrent() ? { title: resolvedTitle, deviceCopyFailed } : null
}

/** Move a server chat to Trash: a soft delete that can be undone or restored from Trash. */
export const moveServerChatToTrash = (
  chatId: string,
  requestScope: ServicePromptRequestScope
): Promise<void> => tldwClient.deleteChat(chatId, { requestScope })

/**
 * Drop this owner's local copy of a chat that is now in Trash, so local
 * history search stops listing it. Reopening the chat after a restore links a
 * fresh copy.
 */
export async function removeLocalCopyOfServerChat(
  chatId: string,
  ownerKey: string,
  options: HistoryOperationOptions & { scope?: ChatScope } = {}
): Promise<boolean> {
  try {
    await removeServerChatMirror({ chatId, ownerKey, ...options })
    return true
  } catch (error) {
    if (!options.signal?.aborted && options.validate_lease?.() !== false)
      console.warn(
        "[chat] Could not remove the local copy of a deleted chat",
        error
      )
    return false
  }
}

/** Bring a chat back from Trash. */
export const restoreServerChatFromTrash = (chatId: string, requestScope: ServicePromptRequestScope) =>
  tldwClient.restoreChat(chatId, { requestScope })
