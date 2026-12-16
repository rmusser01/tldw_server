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

import { removeReasoning } from '@/libs/reasoning'

const DEFAULT_MAX_LENGTH = 140
/** How much of a line is read, as a multiple of the preview length. */
const SCAN_FACTOR = 4
/** The most of one line markdownLineToPlainText reads when called on its own. */
const MAX_LINE_SCAN = 4000
const ELLIPSIS = '…'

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
const INLINE_CODE = /`([^`]+)`/g

/** A backslash-escaped character is held in the private use area until the markup is gone. */
const MARKUP_CHARACTER = /[\\`*_{}[\]()#+\-.!|~<>]/g
const ESCAPED_CHARACTER = new RegExp(String.raw`\\(${MARKUP_CHARACTER.source})`, 'g')
const ESCAPE_OR_CODE = new RegExp(`${ESCAPED_CHARACTER.source}|${INLINE_CODE.source}`, 'g')
const ESCAPE_BASE = 0xe000
const HELD_CHARACTER = /[-]/g
const holdCharacter = (character: string): string =>
  String.fromCharCode(ESCAPE_BASE + character.charCodeAt(0))
const holdLiteral = (value: string): string => value.replace(MARKUP_CHARACTER, holdCharacter)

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

/** Strips one line's Markdown markup: headings, quotes, callouts, lists, tables, HTML, emphasis, code, links. */
export const markdownLineToPlainText = (line: string, preserveSearchText = false, inTable = false): string => {
  const linkLabel = (_match: string, label: string, target: string): string =>
    preserveSearchText && target ? `${label} (${holdLiteral(target)})` : label
  const source = line.slice(0, MAX_LINE_SCAN).trim()
  const held = source.replace(ESCAPE_OR_CODE, (_match, escaped: string | undefined, code: string) =>
    escaped ? holdCharacter(escaped) : holdLiteral(code)
  )
  const blocks = held
    .replace(/^#{1,6}\s+/, '')
    .replace(/\s+#+\s*$/, '')
    .replace(/^(>\s?)+/, '')
    .replace(CALLOUT_MARKER, '')
    .replace(/^([-*+]|\d+[.)])\s+/, '')
    .replace(/^\[[ xX]\]\s+/, '')
    .replace(/\[\[([^\]]+)\]\]/g, replaceWikilink)
  return tableRowToText(blocks, inTable)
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
    .replace(HELD_CHARACTER, (character) => String.fromCharCode(character.charCodeAt(0) - ESCAPE_BASE))
    .replace(/\s+/g, ' ')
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

/** Cuts by character (never through a surrogate pair) and marks the cut. */
const clip = (text: string, maxLength: number, wasCut: boolean): string => {
  const characters = Array.from(text)
  if (characters.length > maxLength) return `${characters.slice(0, maxLength).join('').trimEnd()}${ELLIPSIS}`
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
  const limit = Math.max(1, maxLength) * SCAN_FACTOR
  // Include the low surrogate when the bounded search window ends inside a pair.
  const scanLimit = (input.codePointAt(limit - 1) ?? 0) > 0xffff ? limit + 1 : limit
  const skip = options.skipLine ? comparable(options.skipLine) : ''
  const sourceText = options.multiline ? input.slice(0, scanLimit) : input
  const lines = sourceText.split(/\r?\n/)
  const parts: string[] = []
  let openFence: string | undefined
  let inTable = false
  for (let index = bodyStart(lines); index < lines.length; index += 1) {
    const source = lines[index]
    const line = source.trim()
    const fence = FENCE_LINE.exec(source.replace(/^ {1,3}/, ''))?.[0]
    let literal: string | undefined
    if (openFence) {
      if (fence === line && fence.startsWith(openFence)) {
        openFence = undefined
        continue
      }
      literal = line
    } else if (fence) {
      inTable = false
      // Backtick info strings cannot contain backticks. A tilde fence can.
      if (fence[0] !== '`' || !line.includes('`', fence.length)) {
        openFence = fence
        continue
      }
      // A standalone code span ends on this line and cannot affect the next.
      if (!line.endsWith(fence)) continue
      literal = line.slice(fence.length, -fence.length).trim()
    }
    // A divider distinguishes borderless tables from pipes in ordinary prose.
    inTable = literal === undefined && line.includes('|') &&
      (inTable || isTableSeparator(lines[index + 1]?.slice(0, scanLimit).trim() ?? ''))
    if (literal === undefined && (!line || isMarkupOnlyLine(line))) continue
    const text = literal !== undefined
      ? literal.slice(0, scanLimit).trimEnd()
      : markdownLineToPlainText(line.slice(0, scanLimit), options.preserveSearchText, inTable)
    if (!text) continue
    if (skip && (literal !== undefined ? comparable(text) : text.toLowerCase()) === skip) continue
    if (!options.multiline) return clip(text, maxLength, (literal ?? line).length > scanLimit)
    parts.push(text)
  }
  return parts.length ? clip(parts.join(' '), maxLength, input.length > scanLimit) : ''
}

/** The inspector and history chooser display excerpts. The original turn stays available for copying. */
export const toChatTurnPreview = (value: string | null | undefined, role?: string, maxLength = 280): string => {
  const text = value ?? ''
  return toPlainPreview(role === 'assistant' ? removeReasoning(text) : text, {
    maxLength,
    multiline: true
  })
}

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
