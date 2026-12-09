/**
 * Dictation origin & caret pinning helper (Horizon 2.5 / M06).
 * Pins the conversation draft revision and textarea selection range when voice
 * dictation starts so late transcripts insert cleanly at the original caret
 * and never inject into a switched conversation.
 */

export interface DictationOriginPin {
  draftRevision: number
  selectionStart: number
  selectionEnd: number
}

export function pinDictationOrigin(
  draftRevision: number,
  currentValue: string,
  selectionStart?: number | null,
  selectionEnd?: number | null
): DictationOriginPin {
  const len = currentValue.length
  const start =
    typeof selectionStart === "number" && Number.isFinite(selectionStart)
      ? Math.max(0, Math.min(len, selectionStart))
      : len
  const end =
    typeof selectionEnd === "number" && Number.isFinite(selectionEnd)
      ? Math.max(start, Math.min(len, selectionEnd))
      : start
  return {
    draftRevision,
    selectionStart: start,
    selectionEnd: end
  }
}

export function applyDictationTranscriptAtOrigin(params: {
  origin: DictationOriginPin
  currentDraftRevision: number
  currentValue: string
  transcript: string
}): { applied: boolean; nextValue: string; nextCaret: number } {
  const { origin, currentDraftRevision, currentValue, transcript } = params
  const cleaned = transcript.trim()
  if (!cleaned || currentDraftRevision !== origin.draftRevision) {
    return {
      applied: false,
      nextValue: currentValue,
      nextCaret: currentValue.length
    }
  }
  const safeStart = Math.max(0, Math.min(currentValue.length, origin.selectionStart))
  const safeEnd = Math.max(safeStart, Math.min(currentValue.length, origin.selectionEnd))
  const before = currentValue.slice(0, safeStart)
  const after = currentValue.slice(safeEnd)
  const leadingSpace = before.length > 0 && !/\s$/.test(before) ? " " : ""
  const trailingSpace = after.length > 0 && !/^\s/.test(after) ? " " : ""
  const inserted = `${leadingSpace}${cleaned}${trailingSpace}`
  const nextValue = `${before}${inserted}${after}`
  const nextCaret = before.length + inserted.length
  return {
    applied: true,
    nextValue,
    nextCaret
  }
}
