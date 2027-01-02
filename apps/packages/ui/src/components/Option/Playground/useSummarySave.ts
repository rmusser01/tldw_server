import { useRef } from "react"
import { useTranslation } from "react-i18next"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import type { ChatCompactionBoundary, ChatSettingsRecord } from "@/types/chat-session-settings"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"

export function useSummarySave(
  updateSettings: (patch: Partial<ChatSettingsRecord>) => Promise<unknown>,
  isCurrent: () => boolean
) {
  const { t } = useTranslation(["playground", "common"])
  const notification = useAntdNotification()
  const latest = useRef(0)

  return async (boundary: ChatCompactionBoundary | null) => {
    const attempt = ++latest.current
    try {
      await updateSettings(boundary
        ? { compactionBoundary: boundary, auxiliaryCompactionModel: boundary.auxiliaryModel }
        : { compactionBoundary: null })
    } catch (error) {
      if (attempt !== latest.current || !isCurrent()) return
      const summary = boundary
        ? t("playground:compaction.saveFailed", "Couldn’t save the chat summary.")
        : t("playground:compaction.clearFailed", "Couldn’t clear the saved chat summary.")
      notification.warning({ role: "alert", message: formatServerRequestErrorToast(error, summary, t) })
    }
  }
}
