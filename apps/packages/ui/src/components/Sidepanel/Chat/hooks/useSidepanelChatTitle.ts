import React from "react"
import { useTranslation } from "react-i18next"
import { useAnnounce } from "@/hooks/useAnnounce"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import type { SidepanelChatOwner } from "@/hooks/useSidepanelChatOwner"
import { useSidepanelChatTabsStore, type SidepanelChatTab } from "@/store/sidepanel-chat-tabs"
import { describeChatTitleDeviceCopyFailure, describeChatTitleRequestError } from "@/utils/server-error-message"
import { isSameTabConversation, readTabConversationTitle, renameTabConversation } from "../tab-conversation-actions"

export function useSidepanelChatTitle(
  activeTab: SidepanelChatTab | undefined,
  titleTargetKey: string,
  owner: SidepanelChatOwner,
  isRestoringChat: boolean
) {
  const { t } = useTranslation(["playground", "sidepanel", "common"])
  const announce = useAnnounce()
  const notification = useAntdNotification()
  // A previous edit must stay retired even if the user switches back to the same tab.
  const activeTitleTarget = React.useMemo(() => ({ titleTargetKey }), [titleTargetKey])
  const activeTitleTargetRef = React.useRef<typeof activeTitleTarget | null>(null)
  React.useLayoutEffect(() => {
    activeTitleTargetRef.current = activeTitleTarget
    return () => { activeTitleTargetRef.current = null }
  }, [activeTitleTarget])

  // The header shows the truncated tab label; a rename starts from the full title.
  const activeTitleTargetIsCurrent = React.useCallback((tab: SidepanelChatTab) => {
    const store = useSidepanelChatTabsStore.getState()
    return activeTitleTargetRef.current === activeTitleTarget &&
      owner.isCurrent() && store.activeTabId === tab.id &&
      store.tabs.some((current) => isSameTabConversation(tab, current))
  }, [activeTitleTarget, owner])

  const loadActiveTabTitle = React.useCallback(async () => {
    if (!activeTab || !activeTitleTargetIsCurrent(activeTab)) return null
    const title = await readTabConversationTitle(activeTab, owner.snapshot.requestScope)
    return activeTitleTargetIsCurrent(activeTab) ? title : null
  }, [activeTab, activeTitleTargetIsCurrent, owner])

  const handleRenameActiveTab = React.useCallback(
    async (nextLabel: string): Promise<boolean> => {
      const trimmed = nextLabel.trim()
      if (!activeTab || !trimmed) return true
      const isCurrent = () => activeTitleTargetIsCurrent(activeTab)
      if (!isCurrent()) return true
      if (isRestoringChat) return false
      try {
        const result = await renameTabConversation(activeTab, trimmed, owner.snapshot.requestScope, isCurrent)
        if (!result || !isCurrent()) return true
        useSidepanelChatTabsStore.getState().renameTab(activeTab.id, result.title)
        if (result.deviceCopyFailed) notification.warning({ message: describeChatTitleDeviceCopyFailure(t) })
        else announce(t("common:chatTitleUpdated", "Chat title updated."))
        return true
      } catch (error) {
        if (!isCurrent()) return true
        notification.error({
          message: t("common:error", "Error"),
          description: describeChatTitleRequestError(error, t, Boolean(activeTab.serverChatId))
        })
        return false
      }
    },
    [activeTab, activeTitleTargetIsCurrent, announce, owner, isRestoringChat, notification, t]
  )

  return { loadActiveTabTitle, handleRenameActiveTab }
}
