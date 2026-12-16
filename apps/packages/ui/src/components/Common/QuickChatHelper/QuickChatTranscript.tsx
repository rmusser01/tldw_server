import React, { useEffect, useRef } from "react"
import { useTranslation } from "react-i18next"
import type { QuickChatMessage as Message } from "@/store/quick-chat"
import { smoothScrollBehavior } from "@/utils/reduced-motion"
import { QuickChatMessage } from "./QuickChatMessage"

type Props = {
  messages: Message[]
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
  if (origin !== log && (origin.parentElement !== log || origin.getAttribute("role") !== "article")) return

  event.preventDefault()
  event.stopPropagation()
  const down = event.key === "ArrowDown"
  const target = origin === log
    ? down ? log.firstElementChild : log.lastElementChild
    : down ? origin.nextElementSibling : origin.previousElementSibling
  if (target instanceof HTMLElement) target.focus()
}

export const QuickChatTranscript = ({ messages, isStreaming, className, children }: Props) => {
  const { t } = useTranslation("common")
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
      aria-label={t("common:chatMessages", "Chat messages")}
      aria-keyshortcuts={populated ? "Alt+ArrowUp Alt+ArrowDown" : undefined}
      tabIndex={populated ? 0 : undefined}
      onKeyDown={populated ? navigateTurns : undefined}>
      {populated ? messages.map((message, index) => (
        <QuickChatMessage
          key={message.id}
          message={message}
          position={index + 1}
          total={messages.length}
          isStreaming={isStreaming}
          isLast={index === messages.length - 1}
        />
      )) : children}
    </div>
  )
}
