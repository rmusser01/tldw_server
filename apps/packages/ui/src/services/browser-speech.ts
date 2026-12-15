let interruptibleSpeech: (() => void) | null = null

export function registerInterruptibleBrowserSpeech(stop: () => void) {
  interruptibleSpeech = stop
  return () => {
    if (interruptibleSpeech === stop) interruptibleSpeech = null
  }
}

export function interruptBrowserSpeech(): void {
  const stop = interruptibleSpeech
  interruptibleSpeech = null
  stop?.()
}

/** Let foreground speech take ownership before it enters the native queue. */
export function speakBrowserUtterance(
  synthesis: SpeechSynthesis,
  utterance: SpeechSynthesisUtterance
): void {
  interruptBrowserSpeech()
  synthesis.speak(utterance)
}
