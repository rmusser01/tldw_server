import { setSetting } from "@/services/settings"

export type WatchlistChatArticle = {
  title?: string
  url?: string
  content?: string
  sourceType?: "item" | "output"
  mediaId?: number
}

export type WatchlistChatHandoffPayload = {
  articles: WatchlistChatArticle[]
  handoffId?: string
  createdAt?: number
  returnPath?: string
  mediaId?: number
}

export type WatchlistChatHandoffNavigate = (to: string) => void

const HTML_TAG_DETECT_REGEX =
  /<\/?(?:html|head|body|div|span|p|br|hr|h[1-6]|ul|ol|li|a|strong|em|b|i|u|code|pre|blockquote|table|thead|tbody|tfoot|tr|th|td|img|section|article|header|footer|nav|main|aside|script|style|noscript|template|svg|figure|figcaption|dl|dt|dd|small|sup|sub|mark|iframe|meta|link|title)\b[^>]*>|<!--[\s\S]*?-->/i

const HTML_ENTITY_MAP: Record<string, string> = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
  mdash: "—",
  ndash: "–",
  hellip: "…",
  lsquo: "‘",
  rsquo: "’",
  ldquo: "“",
  rdquo: "”"
}

const decodeHtmlEntities = (input: string): string =>
  input.replace(/&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);/g, (full, entity: string) => {
    if (entity.startsWith("#x") || entity.startsWith("#X")) {
      const codePoint = Number.parseInt(entity.slice(2), 16)
      return Number.isFinite(codePoint) && codePoint > 0 && codePoint <= 0x10ffff
        ? String.fromCodePoint(codePoint)
        : full
    }
    if (entity.startsWith("#")) {
      const codePoint = Number.parseInt(entity.slice(1), 10)
      return Number.isFinite(codePoint) && codePoint > 0 && codePoint <= 0x10ffff
        ? String.fromCodePoint(codePoint)
        : full
    }
    return HTML_ENTITY_MAP[entity.toLowerCase()] ?? full
  })

const normalizePlainTextLines = (text: string): string =>
  text
    .replace(/\r\n?/g, "\n")
    .replace(/\u00a0/g, " ")
    .split("\n")
    .map((line) => line.replace(/[ \t]+$/g, "").replace(/^[ \t]+/g, (m) => (m.length > 2 ? "  " : m)))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim()

/**
 * Converts HTML markup into clean plain text suitable for pasting into chat prompts.
 * Plain text / Markdown without HTML tags is returned trimmed and intact.
 */
export const stripHtmlForChatContext = (raw: string): string => {
  if (typeof raw !== "string") return ""
  const trimmed = raw.trim()
  if (!trimmed) return ""

  if (!HTML_TAG_DETECT_REGEX.test(trimmed)) {
    return trimmed
  }

  if (typeof DOMParser !== "undefined") {
    try {
      const parser = new DOMParser()
      const doc = parser.parseFromString(trimmed, "text/html")
      doc
        .querySelectorAll("script, style, noscript, template, svg, head")
        .forEach((node) => node.remove())

      const blockSelector =
        "p, div, br, li, h1, h2, h3, h4, h5, h6, tr, blockquote, hr, section, article, header, footer, pre"
      doc.body.querySelectorAll(blockSelector).forEach((el) => {
        if (el.tagName === "BR") {
          el.replaceWith(doc.createTextNode("\n"))
          return
        }
        if (el.tagName === "LI") {
          el.prepend(doc.createTextNode("\n- "))
          el.append(doc.createTextNode("\n"))
          return
        }
        el.prepend(doc.createTextNode("\n"))
        el.append(doc.createTextNode("\n"))
      })

      return normalizePlainTextLines(doc.body.textContent || "")
    } catch {
      // Fall through to regex-based stripping if DOMParser fails.
    }
  }

  const stripped = trimmed
    .replace(/<(script|style|noscript|template|svg|head)\b[^>]*>[\s\S]*?<\/\1>/gi, "")
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<li\b[^>]*>/gi, "\n- ")
    .replace(/<\/(?:p|div|li|h[1-6]|tr|blockquote|section|article|header|footer|pre|ul|ol|table)>/gi, "\n")
    .replace(/<\/?[a-zA-Z][^>]*>/g, "")

  return normalizePlainTextLines(decodeHtmlEntities(stripped))
}

const toNonEmptyString = (value: unknown): string | undefined => {
  if (typeof value !== "string") return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

const toPositiveInt = (value: unknown): number | undefined => {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return Math.trunc(value)
  }
  return undefined
}

export const sanitizeWatchlistReturnPath = (value: unknown): string | undefined => {
  const raw = toNonEmptyString(value)
  if (!raw) return undefined
  if (!raw.startsWith("/") || raw.startsWith("//")) return undefined
  return raw
}

const normalizeArticle = (raw: unknown): WatchlistChatArticle | undefined => {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined
  const obj = raw as Record<string, unknown>
  const title = toNonEmptyString(obj.title)
  const url = toNonEmptyString(obj.url)
  const rawContent = toNonEmptyString(obj.content)
  const content = rawContent ? toNonEmptyString(stripHtmlForChatContext(rawContent)) : undefined
  // Must have at least a title or content
  if (!title && !content) return undefined
  const article: WatchlistChatArticle = {}
  if (title) article.title = title
  if (url) article.url = url
  if (content) article.content = content
  if (obj.sourceType === "item" || obj.sourceType === "output") {
    article.sourceType = obj.sourceType
  }
  const mediaId = toPositiveInt(obj.mediaId)
  if (mediaId != null) {
    article.mediaId = mediaId
  }
  return article
}

export const normalizeWatchlistChatHandoffPayload = (
  value: unknown
): WatchlistChatHandoffPayload | undefined => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined
  const obj = value as Record<string, unknown>
  if (!Array.isArray(obj.articles)) return undefined
  const articles = obj.articles
    .map((a: unknown) => normalizeArticle(a))
    .filter((a): a is WatchlistChatArticle => a != null)
  if (articles.length === 0) return undefined

  const normalized: WatchlistChatHandoffPayload = { articles }
  const handoffId = toNonEmptyString(obj.handoffId)
  if (handoffId) normalized.handoffId = handoffId
  if (typeof obj.createdAt === "number" && Number.isFinite(obj.createdAt) && obj.createdAt > 0) {
    normalized.createdAt = obj.createdAt
  }
  const returnPath = sanitizeWatchlistReturnPath(obj.returnPath)
  if (returnPath) normalized.returnPath = returnPath
  const mediaId = toPositiveInt(obj.mediaId)
  if (mediaId != null) normalized.mediaId = mediaId
  return normalized
}

export const getWatchlistChatMediaIds = (
  payload: WatchlistChatHandoffPayload
): number[] => {
  const ids = new Set<number>()
  const topLevel = toPositiveInt(payload.mediaId)
  if (topLevel != null) ids.add(topLevel)
  payload.articles.forEach((article) => {
    const id = toPositiveInt(article.mediaId)
    if (id != null) ids.add(id)
  })
  return Array.from(ids)
}

const formatArticleBlock = (article: WatchlistChatArticle, index?: number): string => {
  const isOutput = article.sourceType === "output"
  const noun = isOutput ? "report" : "article"
  const label = isOutput ? "Report" : "Article"
  const titleText = article.title || (isOutput ? "Untitled report" : "Untitled article")
  const header = index != null
    ? `--- ${label} ${index + 1}: "${titleText}" ---`
    : `--- "${titleText}" ---`
  const lines: string[] = [header]
  if (article.url) {
    lines.push(`URL: ${article.url}`)
  }
  const sanitizedContent = article.content
    ? stripHtmlForChatContext(article.content)
    : ""
  if (sanitizedContent) {
    lines.push(sanitizedContent)
  } else {
    lines.push(`${titleText}${article.url ? ` — ${article.url}` : ""}`)
    lines.push(`(Full content not available for this ${noun})`)
  }
  return lines.join("\n")
}

export const buildWatchlistChatHint = (
  payload: WatchlistChatHandoffPayload
): string => {
  const { articles } = payload
  if (articles.length === 0) return ""

  if (articles.length === 1) {
    const isOutput = articles[0].sourceType === "output"
    const intro = isOutput
      ? "I'd like to discuss this report:\n\n"
      : "I'd like to discuss this article:\n\n"
    return intro + formatArticleBlock(articles[0])
  }

  const allOutputs = articles.every((article) => article.sourceType === "output")
  const allItems = articles.every((article) => article.sourceType !== "output")
  const intro = allOutputs
    ? "I'd like to discuss these reports:\n\n"
    : allItems
      ? "I'd like to discuss these articles:\n\n"
      : "I'd like to discuss these watchlist items:\n\n"
  const blocks = articles.map((a, i) => formatArticleBlock(a, i))
  return intro + blocks.join("\n\n")
}

export const getWatchlistChatTotalChars = (
  payload: WatchlistChatHandoffPayload
): number => {
  return payload.articles.reduce(
    (sum, a) => sum + (a.content?.length ?? 0),
    0
  )
}

const createWatchlistHandoffId = (): string => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID()
  }
  return `wl-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

/**
 * Shared Watchlists → /chat handoff dispatcher.
 * Persists normalized payload to settings, navigates to `/chat`, and emits
 * `tldw:discuss-watchlist` with deduplication metadata and a return path.
 */
export const dispatchWatchlistChatHandoff = async (
  rawPayload: WatchlistChatHandoffPayload,
  navigate?: WatchlistChatHandoffNavigate | null
): Promise<WatchlistChatHandoffPayload | undefined> => {
  const base = normalizeWatchlistChatHandoffPayload(rawPayload)
  if (!base) return undefined

  const normalizedPayload: WatchlistChatHandoffPayload = {
    ...base,
    handoffId: base.handoffId || createWatchlistHandoffId(),
    createdAt: base.createdAt || Date.now(),
    returnPath: base.returnPath || "/watchlists"
  }

  const { DISCUSS_WATCHLIST_PROMPT_SETTING } = await import(
    "@/services/settings/ui-settings"
  )
  await setSetting(DISCUSS_WATCHLIST_PROMPT_SETTING, normalizedPayload)

  if (typeof navigate === "function") {
    navigate("/chat")
  } else if (typeof window !== "undefined") {
    window.location.hash = "#/chat"
  }

  if (typeof window !== "undefined" && typeof CustomEvent !== "undefined") {
    window.dispatchEvent(
      new CustomEvent("tldw:discuss-watchlist", {
        detail: normalizedPayload
      })
    )
  }

  return normalizedPayload
}

export const WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD = 80_000
