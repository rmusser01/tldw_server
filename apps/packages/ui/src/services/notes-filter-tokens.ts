/**
 * The notes search's tag-token cap (W7-4, decision 40, #3101).
 *
 * The server refuses a notes search with more than 20 tag tokens
 * (`_NOTES_KEYWORD_TOKEN_MAX_COUNT` in `endpoints/notes.py`), so a saved filter
 * keeps at most 20 tags, and the list sends at most 20 in all: the Inbox tag,
 * the saved filter's tags and the picked tags together.
 */
export const NOTES_MAX_FILTER_TOKENS = 20

const normalizeToken = (value: unknown): string => String(value || "").trim().toLowerCase()

const dedupeTokens = (values: readonly unknown[]): string[] => {
  const out: string[] = []
  const seen = new Set<string>()
  for (const value of values) {
    const token = normalizeToken(value)
    if (!token || seen.has(token)) continue
    seen.add(token)
    out.push(token)
  }
  return out
}

/**
 * A saved filter's first 20 tags, and the tags it had past them. A filter
 * trimmed earlier passes the tags it left out, so their names survive the
 * filter being stored and read again, until the reader saves it anew.
 */
export const capSavedFilterKeywords = (
  values: readonly unknown[],
  droppedEarlier: unknown = []
): { keywords: string[]; droppedKeywords: string[] } => {
  const all = dedupeTokens([...values, ...(Array.isArray(droppedEarlier) ? droppedEarlier : [])])
  return {
    keywords: all.slice(0, NOTES_MAX_FILTER_TOKENS),
    droppedKeywords: all.slice(NOTES_MAX_FILTER_TOKENS)
  }
}

export type NotesFilterTokenLimit = {
  /** The tags the search sends: the required ones first, then picked ones. */
  tokens: string[]
  /** Tags over the cap, which the search leaves out. */
  omitted: string[]
  /** How many more tags fit. */
  room: number
  /** How many picked tags the search sends, beyond the required ones. */
  pickedApplied: number
}

/**
 * Caps the combined tag list at 20. Required tags (the view's and the saved
 * filter's) come first, because they define what the list is; picked tags
 * fill the rest.
 */
export const limitNotesFilterTokens = ({
  required,
  picked
}: {
  required: readonly unknown[]
  picked: readonly unknown[]
}): NotesFilterTokenLimit => {
  const requiredCount = dedupeTokens(required).length
  const combined = dedupeTokens([...required, ...picked])
  const tokens = combined.slice(0, NOTES_MAX_FILTER_TOKENS)
  return {
    tokens,
    omitted: combined.slice(NOTES_MAX_FILTER_TOKENS),
    room: Math.max(0, NOTES_MAX_FILTER_TOKENS - combined.length),
    pickedApplied: Math.max(0, tokens.length - requiredCount)
  }
}
