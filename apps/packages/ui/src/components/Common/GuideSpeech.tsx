import React from "react"
import { useTTS } from "@/hooks/useTTS"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"

/** Mounted only for a displayed, user-enabled, authored step. */
export default function GuideSpeech({
  text,
  onStop
}: {
  text: string
  onStop: () => void
}) {
  const speech = useTTS({ preserveBrowserSpeech: true })
  const current = React.useRef(speech)
  current.current = speech
  React.useEffect(() => {
    const { speak, cancel } = current.current
    const stop = watchChatAccountChanges((changed) => {
      if (changed) onStop()
    })
    const hide = () => {
      if (document.hidden) onStop()
    }
    document.addEventListener("visibilitychange", hide)
    if (document.hidden) onStop()
    else void speak({ utterance: text, saveClip: false })
    return () => {
      stop()
      document.removeEventListener("visibilitychange", hide)
      cancel()
    }
  }, [text, onStop])
  return null
}
