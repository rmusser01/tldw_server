import { useStorage } from "@plasmohq/storage/hook"
import { DEFAULT_CHAT_SETTINGS } from "@/types/chat-settings"
import { buildChatTextClass } from "@/utils/chat-style"

/** Read the two size preferences once per transcript, keeping each surface's own colors. */
export function useChatTurnSizes() {
  const [user = DEFAULT_CHAT_SETTINGS.chatUserTextSize] = useStorage<string>("chatUserTextSize")
  const [assistant = DEFAULT_CHAT_SETTINGS.chatAssistantTextSize] = useStorage<string>("chatAssistantTextSize")
  return {
    user: buildChatTextClass("default", "default", user),
    assistant: buildChatTextClass("default", "default", assistant)
  }
}
