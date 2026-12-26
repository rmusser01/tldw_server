import React from "react"
import type { ChatHistory, Message } from "@/store/option"

/** Refresh history on greeting changes and keep explicit refreshes available to chat actions. */
export function useGreetingHistorySync(
  messagesRef: { readonly current: Message[] },
  greetingEnabled: boolean,
  project: (messages: Message[]) => ChatHistory,
  setHistory: (history: ChatHistory) => void
) {
  const last = React.useRef<{ messages: Message[]; greetingEnabled: boolean } | null>(null)
  const refresh = React.useCallback(() => {
    setHistory(project(messagesRef.current))
  }, [messagesRef, project, setHistory])

  React.useEffect(() => {
    // A workspace can restore its transcript between StrictMode effect replays.
    const messages = messagesRef.current
    const previous = last.current
    if (previous?.messages === messages && previous.greetingEnabled === greetingEnabled) return
    last.current = { messages, greetingEnabled }
    refresh()
  }, [messagesRef, greetingEnabled, refresh])

  return refresh
}
