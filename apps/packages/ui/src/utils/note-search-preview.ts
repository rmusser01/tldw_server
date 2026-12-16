import { markdownLineToPlainText } from './plain-text-preview'

/** One run of a search excerpt; `match` marks a matched term (NL-07). */
export type NoteSearchSnippetSegment = { text: string; match: boolean }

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

export const formatNoteSearchExcerpt = (segments: NoteSearchSnippetSegment[]): NoteSearchSnippetSegment[] => {
  const source = segments.map(({ text }) => text).join('')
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
