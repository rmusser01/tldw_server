import React from "react"
import { useTTS } from "@/hooks/useTTS"

/** Mounted only for a displayed, user-enabled, authored step. */
export default function GuideSpeech({ text }: { text: string }) {
  const speech = useTTS({ preserveBrowserSpeech: true })
  const current = React.useRef(speech)
  current.current = speech
  React.useEffect(() => {
    const { speak, cancel } = current.current
    if (!document.hidden) void speak({ utterance: text, saveClip: false })
    return cancel
  }, [text])
  return null
}
