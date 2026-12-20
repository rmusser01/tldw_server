import { isTranscriptNavigationKey } from "./ChatTranscriptNavigation"
import React, { useEffect, useRef } from "react"
import { useTranslation } from "react-i18next"
import { formatChatMessageAuthorName, usableReplyModel } from "@/utils/chat-model-label"
import { smoothScrollBehavior } from "@/utils/reduced-motion"

type Props = {
  id?: string
  messages: readonly unknown[]
  label: string
  isStreaming: boolean
  /** Stored history opens at the beginning and must not announce the entire transcript. */
  stored?: boolean
  /** A separate status region announces replies without reading paged history. */
  live?: "polite" | "off"
  /** A refreshed snapshot must not move someone reading earlier messages. */
  preserveScroll?: boolean
  className: string
  children: React.ReactNode
}

const navigateTurns = (event: React.KeyboardEvent<HTMLDivElement>) => {
  if (!isTranscriptNavigationKey(event)) return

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

export const ChatTranscriptLog = ({ id, label, messages, isStreaming, stored = false, live = "polite", preserveScroll = false, className, children }: Props) => {
  const transcript = useRef<HTMLDivElement>(null)
  const populated = messages.length > 0

  useEffect(() => {
    const log = transcript.current
    if (stored || preserveScroll || !log || !messages.length || log.contains(log.ownerDocument.activeElement)) return
    log.scrollTo?.({ top: log.scrollHeight, behavior: smoothScrollBehavior() })
  }, [messages, isStreaming, stored, preserveScroll])

  return (
    <div
      id={id}
      ref={transcript}
      className={`${className} focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus`}
      role={stored ? "region" : "log"}
      aria-live={stored ? undefined : live}
      aria-relevant={stored ? undefined : "additions"}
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
  as?: "div" | "article"
  speakerHeading?: "h2" | "h3"
  message: { timestamp: number } & (
    | { role: "user" | "assistant"; model?: string | null }
    | { speaker: string }
  )
  position: number
  total: number
  className: string
  children: React.ReactNode
  "data-testid"?: string
}

export function ChatTranscriptTurn({ as: Turn = "div", speakerHeading: Heading = "h2", message, position, total, className, children, ...props }: TurnProps) {
  const { t } = useTranslation(["option", "common", "playground"])
  let speaker: string
  if ("speaker" in message) {
    speaker = message.speaker
  } else if (message.role === "user") {
    speaker = t("common:you", "You")
  } else {
    const author = message.model === null
      ? t("option:quickChatHelper.mode.docs", "Docs Q&A")
      : formatChatMessageAuthorName(usableReplyModel(message.model)) || t("common:message.role.assistant", "Assistant")
    speaker = t("playground:aria.replyFrom", "Reply from {{speaker}}", { speaker: author })
  }
  const date = new Date(message.timestamp)
  const heading = Number.isFinite(message.timestamp) && Number.isFinite(date.getTime())
    ? t("playground:aria.turnWithTime", "{{speaker}}, {{time}}", {
        speaker,
        time: date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
      })
    : speaker
  const turnPosition = t("playground:aria.chatTurnPosition", "Chat item {{current}} of {{total}}", {
    current: position, total
  })
  return (
    <Turn
      {...props}
      className={`${className} focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus`}
      role={Turn === "article" ? undefined : "article"}
      tabIndex={-1}
      aria-label={`${heading}, ${turnPosition}`}>
      <Heading className="sr-only">{heading}</Heading>
      {children}
    </Turn>
  )
}
