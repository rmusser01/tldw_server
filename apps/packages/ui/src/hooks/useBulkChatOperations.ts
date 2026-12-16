import React from "react"
import type { TFunction } from "i18next"
import { message as staticMessage } from "antd"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import { describeChatDeleteRequestErrors } from "@/utils/server-error-message"

type UseBulkChatOperationsParams = {
  selectedConversationIds: string[]
  folderApiAvailable: boolean | null
  t: TFunction
  setBulkFolderPickerOpen: (open: boolean) => void
  setBulkTagPickerOpen: (open: boolean) => void
}

export type BulkDeleteResult = {
  deletedConversationIds: Set<string>
  failedConversationIds: Set<string>
}

type RunBulkDeleteParams = {
  message?: Pick<typeof staticMessage, "success" | "warning" | "error">
  selectedConversationIds: string[]
  deleteConversation: (conversationId: string) => Promise<void>
  t: TFunction
  isCurrent?: () => boolean
  permanent?: boolean
  /** Skip the success toast when the caller reports success itself (an Undo offer). */
  quietSuccess?: boolean
}

export const runBulkDelete = async ({
  message = staticMessage,
  selectedConversationIds,
  deleteConversation,
  t,
  isCurrent = () => true,
  permanent = false,
  quietSuccess = false
}: RunBulkDeleteParams): Promise<BulkDeleteResult | null> => {
  if (selectedConversationIds.length === 0 || !isCurrent()) return null

  const results = await Promise.allSettled(
    selectedConversationIds.map(async (conversationId) => {
      if (!isCurrent()) throw new Error("server_history_action_expired")
      await deleteConversation(conversationId)
    })
  )
  if (!isCurrent()) return null
  const deletedConversationIds = new Set<string>()
  const failedConversationIds = new Set<string>()
  const errors: unknown[] = []
  results.forEach((result, index) => {
    const conversationId = selectedConversationIds[index]
    if (result.status === "rejected") {
      errors.push(result.reason)
      failedConversationIds.add(conversationId)
    } else {
      deletedConversationIds.add(conversationId)
    }
  })

  if (errors.length === 0) {
    if (!quietSuccess) {
      message.success(permanent
        ? t("common:chatSidebar.chatsPermanentlyDeleted", { defaultValue: "Chats permanently deleted." })
        : t("sidepanel:multiSelect.deleteSuccess", "Chats moved to trash."))
    }
  } else {
    const recovery = describeChatDeleteRequestErrors(errors, t, { permanent })
    if (deletedConversationIds.size > 0) {
      const counts = { deleted: deletedConversationIds.size, total: selectedConversationIds.length }
      const progress = permanent
        ? t("common:chatSidebar.permanentDeleteProgress", { ...counts, defaultValue: "Permanently deleted {{deleted}} of {{total}} chats." })
        : t("common:chatSidebar.moveToTrashProgress", { ...counts, defaultValue: "Moved {{deleted}} of {{total}} chats to Trash." })
      message.warning(`${progress} ${recovery}`)
    } else {
      message.error(recovery)
    }
  }

  return { deletedConversationIds, failedConversationIds }
}

export const useBulkChatOperations = ({
  selectedConversationIds,
  folderApiAvailable,
  t,
  setBulkFolderPickerOpen,
  setBulkTagPickerOpen
}: UseBulkChatOperationsParams) => {
  const message = useAnnouncingMessage(staticMessage)
  const openBulkFolderPicker = React.useCallback(() => {
    if (folderApiAvailable === false) {
      message.error(
        t(
          "sidepanel:folderPicker.notAvailable",
          "Folder organization is not available on this server"
        )
      )
      return
    }
    if (selectedConversationIds.length === 0) {
      message.warning(
        t(
          "sidepanel:multiSelect.serverOnlyWarning",
          "Select chats saved on the server to apply this action."
        )
      )
      return
    }
    setBulkFolderPickerOpen(true)
  }, [folderApiAvailable, message, selectedConversationIds, setBulkFolderPickerOpen, t])

  const openBulkTagPicker = React.useCallback(() => {
    if (folderApiAvailable === false) {
      message.error(
        t(
          "sidepanel:multiSelect.tagsUnavailable",
          "Tags are not available on this server"
        )
      )
      return
    }
    if (selectedConversationIds.length === 0) {
      message.warning(
        t(
          "sidepanel:multiSelect.serverOnlyWarning",
          "Select chats saved on the server to apply this action."
        )
      )
      return
    }
    setBulkTagPickerOpen(true)
  }, [folderApiAvailable, message, selectedConversationIds, setBulkTagPickerOpen, t])

  return {
    openBulkFolderPicker,
    openBulkTagPicker
  }
}
