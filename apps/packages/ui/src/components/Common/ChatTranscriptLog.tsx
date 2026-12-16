import React, { useEffect, useRef } from "react"
import { useTranslation } from "react-i18next"
import { formatChatMessageAuthorName } from "@/utils/chat-model-label"
import { smoothScrollBehavior } from "@/utils/reduced-motion"

type Props = {
  messages: readonly unknown[]
  label: string
  isStreaming: boolean
  className: string
  children: React.ReactNode
}

const navigateTurns = (event: React.KeyboardEvent<HTMLDivElement>) => {
  if (
    event.defaultPrevented || !event.altKey || event.shiftKey || event.ctrlKey ||
    event.metaKey || event.nativeEvent.isComposing ||
    (event.key !== "ArrowUp" && event.key !== "ArrowDown")
  ) return

  const log = event.currentTarget
  const origin = event.target
  if (!(origin instanceof HTMLElement)) return
  if (origin !== log && (origin.parentElement !== log || !origin.matches('article, [role="article"]'))) return

  event.preventDefault()
  event.stopPropagation()
  const down = event.key === "ArrowDown"
  const target = origin === log
    ? down ? log.firstElementChild : log.lastElementChild
    : down ? origin.nextElementSibling : origin.previousElementSibling
  if (target instanceof HTMLElement) target.focus()
}

export const ChatTranscriptLog = ({ label, messages, isStreaming, className, children }: Props) => {
  const transcript = useRef<HTMLDivElement>(null)
  const populated = messages.length > 0

  useEffect(() => {
    const log = transcript.current
    if (!log || !messages.length || log.contains(log.ownerDocument.activeElement)) return
    log.scrollTo?.({ top: log.scrollHeight, behavior: smoothScrollBehavior() })
  }, [messages, isStreaming])

  return (
    <div
      ref={transcript}
      className={`${className} focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus`}
      role="log"
      aria-live="polite"
      aria-relevant="additions"
      aria-busy={isStreaming || undefined}
      aria-label={label}
      aria-keyshortcuts={populated ? "Alt+ArrowUp Alt+ArrowDown" : undefined}
      tabIndex={populated ? 0 : undefined}
      onKeyDown={populated ? navigateTurns : undefined}>
      {children}
    </div>
  )
}

type TurnProps = {
  message: { role: "user" | "assistant"; model?: string | null; timestamp: number }
  position: number
  total: number
  className: string
  children: React.ReactNode
  "data-testid"?: string
}

export function ChatTranscriptTurn({ message, position, total, className, children, ...props }: TurnProps) {
  const { t } = useTranslation(["option", "common", "playground"])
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
  return (
    <div
      {...props}
      className={`${className} focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus`}
      role="article"
      tabIndex={-1}
      aria-label={`${heading}, ${turnPosition}`}>
      <h2 className="sr-only">{heading}</h2>
      {children}
    </div>
  )
}
