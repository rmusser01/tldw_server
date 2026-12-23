import React from 'react'

import { markdownLineToPlainText } from '@/utils/plain-text-preview'

/** One run of a search excerpt; `match` marks a matched term (NL-07). */
export type NoteSearchSnippetSegment = { text: string; match: boolean }

/**
 * Validate the `snippet` the notes search endpoint returns: a list of
 * `{ text, match }` runs with at least one match. Anything else is null, so
 * the row falls back to the note's first line.
 */
export const normalizeNoteSearchSnippet = (value: unknown): NoteSearchSnippetSegment[] | null => {
  if (!Array.isArray(value) || value.length === 0) return null
  const segments: NoteSearchSnippetSegment[] = []
  for (const entry of value) {
    if (!entry || typeof entry !== 'object') return null
    const { text, match } = entry as { text?: unknown; match?: unknown }
    if (typeof text !== 'string' || typeof match !== 'boolean') return null
    segments.push({ text, match })
  }
  return segments.some((segment) => segment.match) ? segments : null
}

type NoteSearchSnippetProps = {
  id?: string
  segments: NoteSearchSnippetSegment[]
}

/** An offset is exact when the earliest and latest ordered alignments agree. */
const exactTextOffsets = (source: string, preview: string): Map<number, number> | null => {
  const earliest: Array<[previewOffset: number, sourceOffset: number]> = []
  let sourceOffset = -1
  for (let previewOffset = 0; previewOffset < preview.length; previewOffset += 1) {
    // The formatter can insert whitespace and middle dots between table cells.
    if (/[\s·]/u.test(preview[previewOffset])) continue
    sourceOffset = source.indexOf(preview[previewOffset], sourceOffset + 1)
    if (sourceOffset < 0) return null
    earliest.push([previewOffset, sourceOffset])
  }

  const offsets = new Map<number, number>()
  sourceOffset = source.length
  for (let index = earliest.length - 1; index >= 0; index -= 1) {
    const [previewOffset, firstSourceOffset] = earliest[index]
    sourceOffset = source.lastIndexOf(preview[previewOffset], sourceOffset - 1)
    if (sourceOffset === firstSourceOffset) offsets.set(sourceOffset, previewOffset)
  }
  return offsets
}

const formatSearchExcerpt = (segments: NoteSearchSnippetSegment[]): NoteSearchSnippetSegment[] => {
  const source = segments.map(({ text }) => text).join('')
  // Literal characters from the formatter's escape range can produce new text.
  if (/[\ue000-\ue07f]/u.test(source)) return segments

  const preview = markdownLineToPlainText(source)
  if (!preview || preview === source) return segments
  const offsets = exactTextOffsets(source, preview)
  if (!offsets) return segments

  const formatted: NoteSearchSnippetSegment[] = []
  let sourceOffset = 0
  let previewOffset = 0
  for (const segment of segments) {
    const segmentStart = sourceOffset
    sourceOffset += segment.text.length
    if (!segment.match) continue

    const term = segment.text.trim()
    if (!term || term.includes('·')) return segments
    const termStart = segmentStart + segment.text.length - segment.text.trimStart().length
    const start = offsets.get(termStart)
    const end = offsets.get(termStart + term.length - 1)
    if (start === undefined || end === undefined) return segments

    const matchedText = preview.slice(start, end + 1)
    if (matchedText !== term.replace(/\s+/g, ' ')) return segments
    if (previewOffset < start) formatted.push({ text: preview.slice(previewOffset, start), match: false })
    formatted.push({ text: matchedText, match: true })
    previewOffset = end + 1
  }
  if (previewOffset < preview.length) formatted.push({ text: preview.slice(previewOffset), match: false })
  return formatted
}

/**
 * Where a note matched the search: the excerpt as plain text, each matched
 * term in a <mark>. Text renders as React text nodes, never as markup.
 */
export const NoteSearchSnippet = ({ id, segments }: NoteSearchSnippetProps) => (
  <div
    id={id}
    className="mt-1 line-clamp-2 break-words text-xs text-text-muted"
    data-testid="notes-search-snippet"
  >
    {formatSearchExcerpt(segments).map((segment, index) =>
      segment.match ? (
        <mark key={index} className="rounded-sm bg-primary/20 px-0.5 text-text">
          {segment.text}
        </mark>
      ) : (
        <React.Fragment key={index}>{segment.text}</React.Fragment>
      )
    )}
  </div>
)
