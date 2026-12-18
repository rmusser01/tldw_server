let interruptibleSpeech: (() => void) | null = null
let latestRequest = 0

/** Reserve request order before asynchronous provider and voice lookups. */
export function beginBrowserSpeechRequest() {
  const request = ++latestRequest
  return () => request === latestRequest
}

export function hasBrowserSpeechOwner(): boolean {
  return interruptibleSpeech !== null
}

export function registerInterruptibleBrowserSpeech(stop: () => void) {
  interruptibleSpeech = stop
  return () => {
    if (interruptibleSpeech === stop) interruptibleSpeech = null
  }
}

export function interruptBrowserSpeech(synthesis?: SpeechSynthesis | null): void {
  const stop = interruptibleSpeech
  interruptibleSpeech = null
  if (stop) {
    stop()
  } else if (synthesis?.speaking || synthesis?.pending) {
    // Direct native callers may have no session cleanup to register.
    synthesis.cancel()
  }
}

/** Let foreground speech take ownership before it enters the native queue. */
export function speakBrowserUtterance(
  synthesis: SpeechSynthesis,
  utterance: SpeechSynthesisUtterance
): void {
  beginBrowserSpeechRequest()
  interruptBrowserSpeech(synthesis)
  synthesis.speak(utterance)
}
