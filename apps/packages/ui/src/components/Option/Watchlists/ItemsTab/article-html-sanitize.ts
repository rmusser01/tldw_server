import DOMPurify from "dompurify"

const MAX_CACHE_ENTRIES = 150
const sanitizedHtmlCache = new Map<string, string>()

const escapeHtmlAttr = (value: string): string =>
  value
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")

const enhanceSanitizedImages = (html: string, fallbackAlt: string): string => {
  if (!html.includes("<img")) return html
  const safeAlt = escapeHtmlAttr(fallbackAlt.trim() || "Article image")
  return html.replace(/<img\b([^>]*)>/gi, (_match, rawAttrs: string) => {
    let attrs = rawAttrs
    if (!/\bloading\s*=/i.test(attrs)) {
      attrs += ' loading="lazy"'
    }
    if (!/\bdecoding\s*=/i.test(attrs)) {
      attrs += ' decoding="async"'
    }
    if (!/\balt\s*=\s*(?:"[^"]+"|'[^']+'|[^\s>]+)/i.test(attrs)) {
      attrs = attrs.replace(/\balt\s*=\s*(?:""|'')/gi, "")
      attrs += ` alt="${safeAlt}"`
    }
    return `<img${attrs}>`
  })
}

const buildCacheKey = (
  rawHtml: string,
  fallbackImgAlt: string,
  cacheKey?: string | number | null
): string => {
  const head = rawHtml.slice(0, 64)
  const tail = rawHtml.length > 64 ? rawHtml.slice(-64) : ""
  return `${cacheKey ?? ""}|${fallbackImgAlt}|${rawHtml.length}|${head}|${tail}`
}

/**
 * Memoized DOMPurify sanitization for Watchlists article HTML.
 * Ensures embedded images use lazy loading, async decoding, and a localized fallback alt attribute.
 */
export const sanitizeWatchlistArticleHtml = (
  rawHtml: string,
  fallbackImgAlt: string,
  cacheKey?: string | number | null
): string => {
  if (!rawHtml) return ""
  const key = buildCacheKey(rawHtml, fallbackImgAlt, cacheKey)
  const cached = sanitizedHtmlCache.get(key)
  if (cached !== undefined) {
    // Refresh LRU position
    sanitizedHtmlCache.delete(key)
    sanitizedHtmlCache.set(key, cached)
    return cached
  }
  const clean = DOMPurify.sanitize(rawHtml, { USE_PROFILES: { html: true } })
  const enhanced = enhanceSanitizedImages(clean, fallbackImgAlt)
  sanitizedHtmlCache.set(key, enhanced)
  if (sanitizedHtmlCache.size > MAX_CACHE_ENTRIES) {
    const oldestKey = sanitizedHtmlCache.keys().next().value
    if (oldestKey !== undefined) {
      sanitizedHtmlCache.delete(oldestKey)
    }
  }
  return enhanced
}

export const clearSanitizedArticleHtmlCache = (): void => {
  sanitizedHtmlCache.clear()
}
