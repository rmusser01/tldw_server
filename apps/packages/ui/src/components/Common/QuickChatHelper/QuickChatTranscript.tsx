import React from "react"
import { useChatTurnSizes } from "@/hooks/useChatTurnSizes"
import { useTranslation } from "react-i18next"
import type { QuickChatMessage as Message } from "@/store/quick-chat"
import { ChatTranscriptLog } from "../ChatTranscriptLog"
import { QuickChatMessage } from "./QuickChatMessage"

type Props = {
  messages: Message[]
  isStreaming: boolean
  className: string
  children: React.ReactNode
}

export const QuickChatTranscript = ({ messages, isStreaming, className, children }: Props) => {
  const { t } = useTranslation("common")
  const sizes = useChatTurnSizes()
  return (
    <ChatTranscriptLog
      messages={messages}
      isStreaming={isStreaming}
      className={className}
      label={t("common:chatMessages", "Chat messages")}>
      {messages.length ? messages.map((message, index) => (
        <QuickChatMessage
          key={message.id}
          message={message}
          textSizeClass={sizes[message.role]}
          position={index + 1}
          total={messages.length}
          isStreaming={isStreaming}
          isLast={index === messages.length - 1}
        />
      )) : children}
    </ChatTranscriptLog>
  )
}
