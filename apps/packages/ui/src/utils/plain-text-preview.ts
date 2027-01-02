/**
 * One-line plain-text previews of Markdown (NL-04, #3101).
 *
 * Lists show a note's first meaningful line. Raw Markdown there reads as noise
 * (`**Mood:**`, ```` ```sql ````, `[[Title]]`), so this strips the common
 * markup and keeps the words. It is a display helper, not a Markdown parser:
 * anything it does not recognise stays as written.
 *
 * Only the start of a line is read: about four times the preview length.
 * That keeps the emphasis patterns linear in what a preview can show, however
 * long the line is.
 */

import { decodeChatErrorPayload, isChatErrorRecord, publicChatErrorText } from './chat-error-payload'
import { removeReasoning } from '@/libs/reasoning'

const DEFAULT_MAX_LENGTH = 140
/** How much of a line is read, as a multiple of the preview length. */
const SCAN_FACTOR = 4
/** The most of one line markdownLineToPlainText reads when called on its own. */
const MAX_LINE_SCAN = 4000
const ELLIPSIS = '…'
const graphemes = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter() : null

/** Finish the character at a scan boundary without segmenting an entire long note. */
const scanPrefix = (text: string, limit: number): string => {
  if (text.length <= limit) return text
  if (!graphemes || text.charCodeAt(limit) < 128) {
    return text.slice(0, (text.codePointAt(limit - 1) ?? 0) > 0xffff ? limit + 1 : limit)
  }
  // Bound pathological runs of combining marks. Omit an unfinished cluster.
  const probe = text.slice(0, limit + 64)
  const last = graphemes.segment(probe).containing(limit - 1)
  if (!last) return ''
  const end = last.index + last.segment.length
  return probe.slice(0, end === probe.length && end < text.length ? last.index : end)
}

export const firstPreviewCharacter = (text: string): string =>
  graphemes ? graphemes.segment(text).containing(0)?.segment ?? '' : text[Symbol.iterator]().next().value ?? ''

/** Inside fenced code, only the containing quote markers are structural. */
const readQuote = (line: string, maxDepth = Infinity) => {
  const marker = / {0,3}>[ \t]?/y
  let depth = 0
  let offset = 0
  while (depth < maxDepth && offset < MAX_LINE_SCAN && marker.test(line)) {
    offset = marker.lastIndex
    depth++
  }
  return { depth, content: line.slice(offset) }
}

const FENCE_LINE = /^(`{3,}|~{3,})/
const EXCERPT_FENCE = /`{3,}|~{3,}/g
const RULE_LINE = /^([-*_])(\s*\1){2,}\s*$/
const SETEXT_UNDERLINE = /^=+\s*$/
const TABLE_SEPARATOR_LINE = /^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/
const isTableSeparator = (line: string): boolean =>
  line.includes('|') && TABLE_SEPARATOR_LINE.test(line)

const FRONT_MATTER_FENCE = /^---\s*$/
const FRONT_MATTER_END = /^(---|\.\.\.)\s*$/
const FRONT_MATTER_KEY = /^[\w-]+\s*:/
/** Front matter longer than this is not front matter. */
const MAX_FRONT_MATTER_LINES = 50

/** A link or image target: one level of parentheses in the URL, an optional title. */
const LINK_TARGET = String.raw`\(((?:[^()\s]|\([^()\s]*\))*(?:\s+"[^"]*")?)\)`
const IMAGE = new RegExp(String.raw`!\[([^\]]*)\]` + LINK_TARGET, 'g')
const LINK = new RegExp(String.raw`\[([^\]]+)\]` + LINK_TARGET, 'g')
const AUTOLINK = /<((?:https?|mailto):[^<>\s]+)>/g
const HTML_TAG = /<\/?[a-zA-Z][^<>]*>/g
const CALLOUT_MARKER = /^\[![\w-]+\][+-]?\s*/
const MARKUP_CHARACTER = /[\\`*_{}[\]()#+\-.!|~<>]/g
const ESCAPE_OR_TICKS = new RegExp(String.raw`\\(${MARKUP_CHARACTER.source})` + '|`+', 'g')
const PRIVATE_USE = /[\ue000-\uf8ff]/g

/** Only an equally long run closes code. */
const maskInlineCode = (source: string, hold: (text: string) => string, inTable: boolean): string => {
  if (!source.includes('`') && !source.includes('\\')) return source
  // Index each run by width so unmatched openers never rescan the rest of the line.
  const runs = new Map<number, number[]>()
  for (const match of Array.from(source.matchAll(/`+/g)).reverse()) {
    const width = match[0].length
    const positions = runs.get(width) ?? []
    positions.push(match.index)
    runs.set(width, positions)
  }
  let offset = 0
  let masked = ''
  for (const match of source.matchAll(ESCAPE_OR_TICKS)) {
    if (match.index < offset) continue
    const end = match.index + match[0].length
    if (match[1]) {
      masked += source.slice(offset, match.index) + hold(match[1])
      offset = end
      continue
    }
    const positions = runs.get(match[0].length)
    if (!positions) continue
    while (positions.length && positions[positions.length - 1] < end) positions.pop()
    const close = positions.pop()
    if (close === undefined) continue
    let code = source.slice(end, close)
    // GFM table cells unescape pipes even in code. Paired backslashes stay literal.
    if (inTable) code = code.replace(/\\([\\|])/g, (pair, next) => next === '|' ? '|' : pair)
    const padded = code.startsWith(' ') && code.endsWith(' ') && /[^ ]/.test(code)
    masked += source.slice(offset, match.index) + hold(padded ? code.slice(1, -1) : code)
    offset = close + match[0].length
  }
  return masked + source.slice(offset)
}

/** `[[id:UUID]]` links name a note by id; the raw id is not preview text (XP-14). */
const ID_WIKILINK_PREFIX = /^id:/i

const replaceWikilink = (_match: string, inner: string): string => {
  const [target, alias] = inner.split('|')
  if (alias?.trim()) return alias.trim()
  const text = (target || '').trim()
  return ID_WIKILINK_PREFIX.test(text) ? '' : text
}

/** `| a | b |` reads as "a · b". */
const tableRowToText = (line: string, inTable: boolean): string =>
  inTable || line.startsWith('|')
    ? line
        .replace(/^\|/, '')
        .replace(/\|\s*$/, '')
        .split('|')
        .map((cell) => cell.trim())
        .filter(Boolean)
        .join(' · ')
    : line

/** Chat search joins adjacent bordered rows with a space, including the alignment row. */
const searchTableToText = (line: string): string => {
  if (!line.includes('| |')) return tableRowToText(line, false)
  const rows = line.replace(/^…|…$/g, '').split(/(?<=\|) (?=\|)/)
  const divider = rows.findIndex(row => row.startsWith('|') && row.endsWith('|') && isTableSeparator(row))
  if (divider < 0) return tableRowToText(line, false)
  rows.splice(divider, 1)
  const text = tableRowToText(rows.join('|'), true)
  return (line.startsWith(ELLIPSIS) ? ELLIPSIS : '') + text + (line.endsWith(ELLIPSIS) ? ELLIPSIS : '')
}

/** Strips one line's Markdown markup: headings, quotes, callouts, lists, tables, HTML, emphasis, code, links. */
export const markdownLineToPlainText = (line: string, preserveSearchText = false, inTable = false): string => {
  const source = readQuote(scanPrefix(line, MAX_LINE_SCAN).trim()).content.trimStart()
  // Pick unused characters from the private-use area so existing glyphs round-trip.
  const reserved = new Set(source.match(PRIVATE_USE))
  const literals = new Map<string, string>()
  let next = 0xe000
  const hold = (value: string) => {
    while (reserved.has(String.fromCharCode(next))) next++
    const marker = String.fromCharCode(next++)
    literals.set(marker, value)
    return marker
  }
  const holdLiteral = (value: string) => value.replace(MARKUP_CHARACTER, hold)
  const linkLabel = (_match: string, label: string, target: string): string =>
    preserveSearchText && target ? `${label} (${holdLiteral(target)})` : label
  const blocks = maskInlineCode(source, hold, inTable || source.startsWith('|'))
    .replace(/^#{1,6}\s+/, '')
    .replace(/\s+#+\s*$/, '')
    .replace(CALLOUT_MARKER, '')
    .replace(/^([-*+]|\d+[.)])\s+/, '')
    .replace(/^\[[ xX]\]\s+/, '')
    .replace(/\[\[([^\]]+)\]\]/g, replaceWikilink)
  const text = preserveSearchText && !inTable ? searchTableToText(blocks) : tableRowToText(blocks, inTable)
  return text
    .replace(AUTOLINK, (_match, target: string) => preserveSearchText ? holdLiteral(target) : target)
    .replace(HTML_TAG, (tag, offset: number, text: string) => {
      // A type argument in List<String> is part of the text, unlike a line break in word<br/>.
      const typeArgument = offset > 0 && /\w/.test(text[offset - 1]) &&
        /^<[A-Z]\w*(?:,\s*[A-Z]\w*)*>$/.test(tag) && !/^<(?:a|b|br|div|em|i|p|s|span|strong|u)>$/i.test(tag)
      return preserveSearchText || typeArgument ? holdLiteral(tag) : ' '
    })
    .replace(IMAGE, linkLabel)
    .replace(LINK, linkLabel)
    .replace(/(\*\*|__)(?=\S)(.+?)(?<=\S)\1/g, '$2')
    .replace(/(^|[^\w*])\*(?=\S)([^*]+?)(?<=\S)\*(?![\w*])/g, '$1$2')
    .replace(/(^|[^\w_])_(?=\S)([^_]+?)(?<=\S)_(?![\w_])/g, '$1$2')
    .replace(/~~(?=\S)(.+?)(?<=\S)~~/g, '$1')
    .replace(/\s+/g, ' ')
    .replace(PRIVATE_USE, character => literals.get(character) ?? character)
    .trim()
}

const isMarkupOnlyLine = (line: string): boolean =>
  RULE_LINE.test(line) ||
  SETEXT_UNDERLINE.test(line) ||
  isTableSeparator(line)

const comparable = (value: string): string => markdownLineToPlainText(value).toLowerCase()

/** The index of the first line after YAML front matter, or 0 when there is none. */
const bodyStart = (lines: readonly string[]): number => {
  if (!FRONT_MATTER_FENCE.test(lines[0] ?? '') || !FRONT_MATTER_KEY.test(lines[1] ?? '')) return 0
  const limit = Math.min(lines.length, MAX_FRONT_MATTER_LINES)
  for (let index = 2; index < limit; index += 1) {
    if (FRONT_MATTER_END.test(lines[index])) return index + 1
  }
  return 0
}

/** Clip literal text by displayed character. Indicate earlier truncation even if the text fits. */
export const clipPlainText = (text: string, maxLength: number, wasCut = false): string => {
  if (text.length > maxLength) {
    let count = 0
    let end = 0
    for (const part of graphemes?.segment(text) ?? text) {
      if (count++ >= maxLength) return text.slice(0, end).trimEnd() + ELLIPSIS
      end += typeof part === 'string' ? part.length : part.segment.length
    }
  }
  return wasCut ? `${text}${ELLIPSIS}` : text
}

type PlainPreviewOptions = {
  /** A line whose text matches this one is skipped (a note body that repeats its title). */
  skipLine?: string | null
  maxLength?: number
  /** Join successive lines for search results where the match can follow a heading. */
  multiline?: boolean
  /** Keep link destinations and literal tags that the server can match. */
  preserveSearchText?: boolean
}

/**
 * By default, the first meaningful line of `markdown` as plain text, cut to `maxLength`
 * characters with "…". Returns "" when nothing but markup (or the skipped line) is left.
 */
export const toPlainPreview = (markdown: string, options: PlainPreviewOptions = {}): string => {
  const maxLength = options.maxLength ?? DEFAULT_MAX_LENGTH
  const input = String(markdown || '')
  const scanLimit = Math.max(1, maxLength) * SCAN_FACTOR
  const skip = options.skipLine ? comparable(options.skipLine) : ''
  const sourceText = options.multiline ? scanPrefix(input, scanLimit) : input
  const lines = sourceText.split(/\r?\n/)
  const parts: string[] = []
  let openFence: { marker: string; depth: number } | undefined
  let tableDepth: number | undefined
  for (let index = bodyStart(lines); index < lines.length; index += 1) {
    const { depth, content } = readQuote(lines[index], openFence?.depth)
    if (openFence && depth < openFence.depth) openFence = undefined
    const line = content.trim()
    const fence = FENCE_LINE.exec(content.replace(/^ {1,3}/, ''))?.[0]
    let literal: string | undefined
    if (openFence) {
      if (fence === line && fence.startsWith(openFence.marker)) {
        openFence = undefined
        continue
      }
      literal = line
    } else if (fence) {
      tableDepth = undefined
      // Backtick info strings cannot contain backticks. A tilde fence can.
      if (fence[0] !== '`' || !line.includes('`', fence.length)) {
        openFence = { marker: fence, depth }
        continue
      }
      // A standalone code span ends on this line and cannot affect the next.
      if (!line.endsWith(fence)) continue
      literal = line.slice(fence.length, -fence.length).trim()
    }
    // A divider distinguishes borderless tables from pipes in ordinary prose.
    if (literal !== undefined || !line.includes('|')) {
      tableDepth = undefined
    } else if (tableDepth !== depth) {
      const next = readQuote(lines[index + 1]?.slice(0, scanLimit) ?? '')
      tableDepth = next.depth === depth && isTableSeparator(next.content.trim()) ? depth : undefined
    }
    if (literal === undefined && (!line || isMarkupOnlyLine(line))) continue
    const prefix = scanPrefix(literal ?? line, scanLimit)
    const text = literal !== undefined
      ? prefix.trimEnd()
      : markdownLineToPlainText(prefix, options.preserveSearchText, tableDepth !== undefined)
    if (!text) continue
    if (skip && (literal !== undefined ? comparable(text) : text.toLowerCase()) === skip) continue
    if (!options.multiline) return clipPlainText(text, maxLength, (literal ?? line).length > prefix.length)
    parts.push(text)
  }
  return parts.length ? clipPlainText(parts.join(' '), maxLength, input.length > sourceText.length) : ''
}

/** Only assistant turns use the stored error format. User examples stay literal. */
export const toChatTurnPreview = (value: string | null | undefined, role?: string, maxLength = 280): string => {
  const text = value ?? ''
  if (role === 'assistant' && isChatErrorRecord(text)) {
    const error = decodeChatErrorPayload(text)
    return error ? toPlainPreview(publicChatErrorText(error), { maxLength, multiline: true }) : ''
  }
  return toPlainPreview(role === 'assistant' ? removeReasoning(text) : text, {
    maxLength,
    multiline: true
  })
}

/** Reserve one of the reply label's 140 characters for the ellipsis. */
export const toReplyTargetPreview = (message: string, role: string, fallback: string): string =>
  toChatTurnPreview(message, role, 139).replace(/\s+/g, ' ').trim() || fallback

/** Search result cards can match terms after a title, in code or in a link target. */
export const toSearchResultPreview = (source: string, maxLength: number): string =>
  toPlainPreview(source, { maxLength, multiline: true, preserveSearchText: true })

/** Format the server-selected chat excerpt while keeping its match window. */
export const toChatMatchPreview = (snippet: string | null | undefined): string => {
  const excerpt = snippet?.trim()
  if (!excerpt) return ''

  // The server already bounds the excerpt. Formatting can make it slightly longer.
  const formatProse = (part: string) =>
    toPlainPreview(part, { maxLength: Infinity, preserveSearchText: true })
  const parts: string[] = []
  let offset = 0
  const fences = Array.from(excerpt.matchAll(EXCERPT_FENCE))
  const hasInfoString = (match: RegExpMatchArray) =>
    /[^\s…]/.test(excerpt[(match.index ?? 0) + match[0].length] ?? '')

  let openFence: string | undefined
  let ambiguousLeadingFence = false
  if (excerpt.startsWith(ELLIPSIS) && fences.length > 0) {
    if (hasInfoString(fences[0])) {
      openFence = undefined
    } else if (fences.length >= 2 && hasInfoString(fences[1])) {
      openFence = fences[0][0]
    } else {
      ambiguousLeadingFence = true
    }
  }

  // The server flattens line breaks. Keep code between visible fences literal.
  for (const match of fences) {
    const fence = match[0]
    const matchIndex = match.index ?? 0
    if (openFence && !fence.startsWith(openFence)) continue
    const part = excerpt.slice(offset, matchIndex)
    // A left-clipped excerpt may start inside code and show only the closing fence.
    const keepLiteral = Boolean(openFence) || (offset === 0 && ambiguousLeadingFence)
    parts.push(keepLiteral ? part.trim() : formatProse(part))
    openFence = openFence ? undefined : fence
    offset = matchIndex + fence.length
  }
  const tail = excerpt.slice(offset)
  parts.push(openFence ? tail.trim() : formatProse(tail))
  return parts.filter(Boolean).join(' ')
}
