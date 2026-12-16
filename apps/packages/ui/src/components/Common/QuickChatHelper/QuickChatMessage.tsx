import React from "react"
import { QuickChatMessage as QuickChatMessageType } from "@/store/quick-chat"
import { formatChatMessageAuthorName } from "@/utils/chat-model-label"
import { classNames } from "@/libs/class-name"
import { useTranslation } from "react-i18next"
import { useStorage } from "@plasmohq/storage/hook"
import { DEFAULT_CHAT_SETTINGS } from "@/types/chat-settings"

const Markdown = React.lazy(() => import("@/components/Common/Markdown"))

type Props = {
  message: QuickChatMessageType
  isStreaming?: boolean
  isLast?: boolean
  position?: number
  total?: number
}

export const QuickChatMessage = React.memo(function QuickChatMessage({
  message,
  isStreaming = false,
  position = 1,
  total = 1,
  isLast = false
}: Props) {
  const { t } = useTranslation(["option", "common", "playground"])
  const [renderMermaidDiagrams] = useStorage(
    "renderMermaidDiagrams",
    DEFAULT_CHAT_SETTINGS.renderMermaidDiagrams
  )
  const isUser = message.role === "user"
  const author = message.model === null
    ? t("option:quickChatHelper.mode.docs", "Docs Q&A")
    : formatChatMessageAuthorName(message.model) || t("common:message.role.assistant", "Assistant")
  const speaker = isUser
    ? t("common:you", "You")
    : t("playground:aria.replyFrom", "Reply from {{speaker}}", { speaker: author })
  const heading = t("playground:aria.turnWithTime", "{{speaker}}, {{time}}", {
    speaker,
    time: new Date(message.timestamp).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
  })
  const turnPosition = t("playground:aria.chatTurnPosition", "Chat item {{current}} of {{total}}", {
    current: position, total
  })
  const showStreamingCursor = isStreaming && isLast && !isUser
  const assistantContent =
    message.content + (showStreamingCursor ? "▋" : "")

  return (
    <div
      className={classNames(
        "flex w-full mb-3 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus",
        isUser ? "justify-end" : "justify-start"
      )}
      role="article"
      tabIndex={-1}
      aria-label={`${heading}, ${turnPosition}`}>
      <h2 className="sr-only">{heading}</h2>
      <div
        className={classNames(
          "max-w-[85%] rounded-lg px-3 py-2",
          isUser
            ? "bg-primary text-primary-foreground"
            : "bg-surface2 text-text"
        )}>
        {isUser ? (
          <p className="text-sm whitespace-pre-wrap break-words">
            {message.content}
          </p>
        ) : (
          <div className="text-sm">
            {message.content ? (
              <React.Suspense
                fallback={
                  <p className="whitespace-pre-wrap break-words">
                    {assistantContent}
                  </p>
                }
              >
                <Markdown
                  message={assistantContent}
                  nestHeadings
                  className="prose prose-sm dark:prose-invert prose-p:leading-relaxed prose-pre:p-0 max-w-none"
                  enableMermaidDiagrams={
                    message.role !== "user" &&
                    renderMermaidDiagrams !== false &&
                    !showStreamingCursor &&
                    !message.failure
                  }
                />
              </React.Suspense>
            ) : showStreamingCursor ? (
              <span className="inline-block animate-pulse">▋</span>
            ) : null}
            {message.failure && (
              <p className="mt-1 text-sm text-danger [overflow-wrap:anywhere]">
                {message.failure}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  )
})

export default QuickChatMessage
