/** One browser dictation. Its transcript grows and is corrected while the user may also edit the text. */
export type DictationSession = {
  /** The text to add to, and the words already in it when the user last changed it. */
  base?: string
  heard?: string
  transcript?: string
  written?: string
}

/**
 * Add a finished transcript to the message. With a session, `transcript` is everything
 * heard so far: it replaces the interim words written before and leaves edits alone.
 */
export const appendDictationTranscript = (
  currentMessage: string | null | undefined,
  transcript: string,
  session?: DictationSession
): string => {
  const current = String(currentMessage || "")
  if (!session) return joinDictation(current, transcript)
  if (session.written !== current) {
    session.base = current
    session.heard = session.transcript ?? ""
  }
  const { base = "", heard = "" } = session
  // Corrected words no longer match what was heard, so skip as many of them.
  const added = transcript.startsWith(heard)
    ? transcript.slice(heard.length)
    : transcript.trim().split(/\s+/).slice(heard.trim().split(/\s+/).length).join(" ")
  session.transcript = transcript
  session.written = joinDictation(base, added)
  return session.written
}

const joinDictation = (current: string, transcript: string): string => {
  const text = transcript.trim()
  if (!text) return current
  if (!current.trim()) return text
  return `${current.trimEnd()} ${text}`
}
