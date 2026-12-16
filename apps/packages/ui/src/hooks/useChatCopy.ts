import { useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { useAnnounce } from "@/hooks/useAnnounce"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import { writeClipboardText } from "@/utils/write-clipboard-text"

export function useChatCopy(toasts?: { success: string; error: string }) {
  const { t } = useTranslation(["playground", "common"])
  const announce = useAnnounce()
  const message = useAnnouncingMessage()
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const attempt = useRef(0)

  useEffect(() => () => { attempt.current++ }, [])

  useEffect(() => {
    if (copiedId === null) return
    const timer = setTimeout(() => setCopiedId(null), 1500)
    return () => clearTimeout(timer)
  }, [copiedId])

  const handleCopy = async (id: string, text: string) => {
    const current = ++attempt.current
    setCopiedId(null)
    try {
      await writeClipboardText(text)
    } catch {
      if (current === attempt.current) {
        message.error(toasts?.error ?? t("playground:clipboardDenied", "Couldn't copy. Check clipboard permissions and try again."))
      }
      return
    }
    if (current !== attempt.current) return
    setCopiedId(id)
    if (toasts) message.success(toasts.success)
    else announce(t("common:codeCopied", "Copied"))
  }

  return { copiedId, handleCopy }
}
