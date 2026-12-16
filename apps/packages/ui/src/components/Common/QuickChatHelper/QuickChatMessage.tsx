import React from "react"
import { QuickChatMessage as QuickChatMessageType } from "@/store/quick-chat"
import { ChatTranscriptTurn } from "../ChatTranscriptLog"
import { classNames } from "@/libs/class-name"
import { useStorage } from "@plasmohq/storage/hook"
import { DEFAULT_CHAT_SETTINGS } from "@/types/chat-settings"

const Markdown = React.lazy(() => import("@/components/Common/Markdown"))

type Props = {
  message: QuickChatMessageType
  isStreaming?: boolean
  isLast?: boolean
  textSizeClass?: string
  position?: number
  total?: number
}

export const QuickChatMessage = React.memo(function QuickChatMessage({
  message,
  isStreaming = false,
  textSizeClass = "text-message",
  position = 1,
  total = 1,
  isLast = false
}: Props) {
  const [renderMermaidDiagrams] = useStorage(
    "renderMermaidDiagrams",
    DEFAULT_CHAT_SETTINGS.renderMermaidDiagrams
  )
  const isUser = message.role === "user"
  const showStreamingCursor = isStreaming && isLast && !isUser
  const assistantContent =
    message.content + (showStreamingCursor ? "▋" : "")

  return (
    <ChatTranscriptTurn
      message={message}
      position={position}
      total={total}
      className={classNames("flex w-full mb-3", isUser ? "justify-end" : "justify-start")}>
      <div
        className={classNames(
          "max-w-[85%] rounded-lg px-3 py-2",
          isUser
            ? "bg-primary text-primary-foreground"
            : "bg-surface2 text-text"
        )}>
        {isUser ? (
          <p className={classNames(textSizeClass, "whitespace-pre-wrap [overflow-wrap:anywhere]")}>
            {message.content}
          </p>
        ) : (
          <div className={textSizeClass}>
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
                  className={classNames("prose dark:prose-invert prose-p:leading-relaxed prose-pre:p-0 max-w-none [overflow-wrap:anywhere]", textSizeClass)}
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
    </ChatTranscriptTurn>
  )
})

export default QuickChatMessage
