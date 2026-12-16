import { useStoreMessageOption } from "@/store/option"
import { useVoiceChatStream } from "@/hooks/useVoiceChatStream"
import {
  normalizeVoiceConversationRuntimeError,
  type VoiceConversationRuntimeError
} from "@/services/tldw/voice-conversation"
import type { useVoiceChatMessages } from "@/hooks/useVoiceChatMessages"

export interface UseBoundVoiceChatStreamOptions {
  active: boolean
  voiceChatMessages: ReturnType<typeof useVoiceChatMessages>
  systemPrompt?: string | null
  onErrorToast: (error: VoiceConversationRuntimeError, cause?: unknown) => void
  onWarningToast: (warningType: string | undefined) => void
  onDisableVoiceChat: () => void
}

export const useBoundVoiceChatStream = ({
  active,
  voiceChatMessages,
  systemPrompt = null,
  onErrorToast,
  onWarningToast,
  onDisableVoiceChat
}: UseBoundVoiceChatStreamOptions) => {
  const conversationId = useStoreMessageOption(
    (state) => state.serverChatId ?? state.historyId ?? null
  )
  return useVoiceChatStream({
    active,
    chatContext: {
      conversationId,
      systemPrompt,
      history: (voiceChatMessages.history || []).map((entry) => ({
        role: entry.role,
        content: entry.content
      }))
    },
    onTranscript: (text, meta) => {
      voiceChatMessages.beginTurn(text, meta?.turnId)
    },
    onAssistantDelta: (delta, turnId) => {
      voiceChatMessages.appendAssistantDelta(delta, turnId)
    },
    onAssistantMessage: (text, turnId) => {
      void voiceChatMessages.finalizeAssistant(text, turnId)
    },
    onInterrupted: ({ turnId, reason, partialText }) => {
      void voiceChatMessages.interruptTurn(turnId, reason, partialText)
    },
    onError: (msg, cause) => {
      const runtimeError = normalizeVoiceConversationRuntimeError(msg)
      onErrorToast(runtimeError, cause)
      void voiceChatMessages.failTurn(runtimeError.reason)
      onDisableVoiceChat()
    },
    onWarning: onWarningToast
  })
}
