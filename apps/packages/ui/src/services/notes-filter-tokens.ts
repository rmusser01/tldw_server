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
 * A saved filter's first 20 tags, and how many more it had. A filter trimmed
 * earlier passes its earlier count, so the count survives being stored.
 */
export const capSavedFilterKeywords = (
  values: readonly unknown[],
  droppedEarlier: unknown = 0
): { keywords: string[]; droppedKeywordCount: number } => {
  const keywords = dedupeTokens(values)
  const earlier = Number(droppedEarlier)
  return {
    keywords: keywords.slice(0, NOTES_MAX_FILTER_TOKENS),
    droppedKeywordCount:
      Math.max(0, keywords.length - NOTES_MAX_FILTER_TOKENS) +
      (Number.isInteger(earlier) && earlier > 0 ? earlier : 0)
  }
}

export type NotesFilterTokenLimit = {
  /** The tags the search sends: the required ones first, then picked ones. */
  tokens: string[]
  /** Tags over the cap, which the search leaves out. */
  omitted: string[]
  /** How many more tags fit. */
  room: number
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
  const combined = dedupeTokens([...required, ...picked])
  return {
    tokens: combined.slice(0, NOTES_MAX_FILTER_TOKENS),
    omitted: combined.slice(NOTES_MAX_FILTER_TOKENS),
    room: Math.max(0, NOTES_MAX_FILTER_TOKENS - combined.length)
  }
}
