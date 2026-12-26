import { temporaryChatCopy } from "@/utils/chat-persistence-status"
import React from "react"
import { Modal } from "antd"
import { useTranslation } from "react-i18next"
import { isFireFoxPrivateMode } from "@/utils/is-private-mode"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import {
  getPersistenceModeLabel as describePersistenceMode,
  getPersistenceModePillLabel
} from "@/hooks/playground/usePersistenceMode"

export interface UseTemporaryChatToggleOptions {
  temporaryChat: boolean
  setTemporaryChat: (value: boolean) => void
  messagesLength: number
  clearChat: () => boolean | void
}

export interface UseTemporaryChatToggleResult {
  handleToggleTemporaryChat: (next: boolean) => void
  getPersistenceModeLabel: (isTemporary: boolean) => string
  getPersistenceModeChipLabel: (isTemporary: boolean) => string
  currentModeLabel: string
  currentModeChipLabel: string
}

/**
 * Hook that manages temporary chat toggle logic with confirmation modals.
 * Handles Firefox private mode detection, message clearing confirmations, etc.
 */
export const useTemporaryChatToggle = (
  options: UseTemporaryChatToggleOptions
): UseTemporaryChatToggleResult => {
  const { temporaryChat, setTemporaryChat, messagesLength, clearChat } = options
  const { t } = useTranslation(["playground", "sidepanel", "common"])
  const notification = useAntdNotification()

  const getPersistenceModeLabel = React.useCallback(
    (isTemporary: boolean) => describePersistenceMode(t, isTemporary),
    [t]
  )
  const getPersistenceModeChipLabel = React.useCallback(
    (isTemporary: boolean) => getPersistenceModePillLabel(t, isTemporary),
    [t]
  )

  const handleToggleTemporaryChat = React.useCallback(
    (next: boolean) => {
      if (isFireFoxPrivateMode) {
        notification.error({
          message: t(
            "sidepanel:errors.privateModeTitle",
            "tldw can't save data"
          ),
          description: t(
            "sidepanel:errors.privateModeDescription",
            "Firefox Private Mode does not support saving chat history. Temporary chat is enabled by default. More fixes coming soon."
          )
        })
        return
      }

      const hadMessages = messagesLength > 0

      if (!next && temporaryChat && hadMessages) {
        notification.warning({
          message: t(
            "sidepanel:composer.privateChatLockedTitle",
            temporaryChatCopy.lockedTitle
          ),
          description: t(
            "sidepanel:composer.privateChatLockedBody",
            temporaryChatCopy.lockedBody
          )
        })
        return
      }

      // Show confirmation when enabling temporary mode with existing messages
      if (next && hadMessages) {
        Modal.confirm({
          title: t(
            "sidepanel:composer.tempChatConfirmTitle",
            temporaryChatCopy.startTitle
          ),
          content: t(
            "sidepanel:composer.tempChatConfirmContent",
            temporaryChatCopy.startBody
          ),
          okText: t("common:confirm", "Confirm"),
          cancelText: t("common:cancel", "Cancel"),
          onOk: () => {
            if (clearChat() === false) return
            setTemporaryChat(next)
            notification.info({
              message: t(
                "sidepanel:composer.tempChatClearedMessages",
                "Temporary chat enabled. Previous messages cleared."
              ),
              placement: "bottomRight",
              duration: 2.5
            })
          }
        })
        return
      }

      // Show confirmation when disabling temporary mode with existing messages
      if (!next && hadMessages) {
        Modal.confirm({
          title: t(
            "sidepanel:composer.tempChatDisableConfirmTitle",
            "Leave Temporary chat?"
          ),
          content: t(
            "sidepanel:composer.tempChatDisableConfirmContent",
            "This will clear your current Temporary chat. New messages can be stored in chat history."
          ),
          okText: t("common:confirm", "Confirm"),
          cancelText: t("common:cancel", "Cancel"),
          onOk: () => {
            if (clearChat() === false) return
            setTemporaryChat(next)
            notification.info({
              message: t(
                "sidepanel:composer.tempChatDisabledClearedMessages",
                "Temporary chat disabled. Previous messages cleared."
              ),
              placement: "bottomRight",
              duration: 2.5
            })
          }
        })
        return
      }

      // No confirmation needed when toggling with no messages
      if (hadMessages && clearChat() === false) return
      setTemporaryChat(next)

      const modeLabel = getPersistenceModeLabel(next)
      notification.info({
        message: modeLabel,
        placement: "bottomRight",
        duration: 2.5
      })
    },
    [
      clearChat,
      getPersistenceModeLabel,
      messagesLength,
      notification,
      setTemporaryChat,
      temporaryChat,
      t
    ]
  )

  // Memoized labels for current state
  const currentModeLabel = React.useMemo(
    () => getPersistenceModeLabel(temporaryChat),
    [getPersistenceModeLabel, temporaryChat]
  )

  const currentModeChipLabel = React.useMemo(
    () => getPersistenceModeChipLabel(temporaryChat),
    [getPersistenceModeChipLabel, temporaryChat]
  )

  return {
    handleToggleTemporaryChat,
    getPersistenceModeLabel,
    getPersistenceModeChipLabel,
    currentModeLabel,
    currentModeChipLabel
  }
}
