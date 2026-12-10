import { message } from "antd"
import { showAnnouncedMessage, type Announce } from "@/components/a11y/LiveAnnouncer"
import { ChatExportTooLargeError } from "@/services/chat-transcript-export"
import { isExplicitRequestCancellation } from "@/services/request-events"
import type { ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import { ChatTranscriptDownloadError } from "@/utils/chat-transcript"
import { describeChatExportRequestError } from "@/utils/server-error-message"

const exporting = new Set<string>()

type ChatExportTranslator = (key: string, fallback: string) => string

export const describeUnverifiedChatExport = (t: ChatExportTranslator): string =>
  t("common:requestError.chatExportAccountUnverified", "Could not verify the active account. Try exporting again.")

/**
 * Run one chat's export with visible progress (CS-09): "Exporting chat…"
 * while it runs, then whether it worked. A second click on the same chat
 * while it is exporting is ignored. A chat over the reading limit is too
 * large to export here, which no retry fixes, so it isn't offered.
 *
 * `run` resolves `false` when the export didn't happen (the device export
 * reports that rather than throwing).
 */
export const runChatExport = async ({
  chatId,
  t,
  run,
  requestScope,
  isCurrent = () => true,
  announce
}: {
  chatId: string
  t: ChatExportTranslator
  run: () => Promise<unknown>
  requestScope?: ServicePromptRequestScope
  isCurrent?: () => boolean
  announce?: Announce
}) => {
  const ownerKey = requestScope ? `${chatDraftOwnerKey(requestScope)}:` : ""
  const key = `chat-export:${ownerKey}${chatId}`
  if (!isCurrent() || exporting.has(key)) return
  exporting.add(key)
  message.loading({ key, content: t("common:chatSidebar.exporting", "Exporting chat…"), duration: 0 })
  try {
    const done = await run()
    if (!isCurrent()) {
      message.destroy(key)
    } else if (done === false) {
      showAnnouncedMessage(message, "error", {
        key,
        content: t("common:requestError.chatExportDeviceReadFailed",
          "Could not read this chat on this device. Check device history and try again.")
      }, announce)
    } else {
      showAnnouncedMessage(message, "success", {
        key,
        content: t("common:chatSidebar.exportSuccess", "Chat exported.")
      }, announce)
    }
  } catch (error) {
    if (!isCurrent() || isExplicitRequestCancellation(error)) {
      message.destroy(key)
      return
    }
    let content: string
    if (error instanceof ChatExportTooLargeError) {
      content = t("common:chatSidebar.exportTooLarge", "This chat is too large to export here. Use Chatbooks to export it.")
    } else if (error instanceof ChatTranscriptDownloadError) {
      content = t("common:requestError.chatExportDownloadFailed",
        "Could not start the download. Check your browser download settings and try again.")
    } else {
      content = describeChatExportRequestError(error, (key, { defaultValue }) => t(key, defaultValue))
    }
    showAnnouncedMessage(message, "error", { key, content }, announce)
  } finally {
    exporting.delete(key)
  }
}
