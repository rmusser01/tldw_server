import { unwrapMcpToolResult } from "@/services/tldw/mcp"
import type { JobPreviewResult, SourceType } from "@/types/watchlists"
import type {
  VerifiedFeedCandidate,
  VerifiedFeedSampleHeadline
} from "./types"

export type VerifiedFeedExtractionResult = {
  verified: VerifiedFeedCandidate[]
  discoveredFeeds: string[]
}

const hasControlChar = (value: string): boolean => {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i)
    if (code <= 0x1f || code === 0x7f) return true
  }
  return false
}

const GENERIC_FEED_PATH_SEGMENTS = new Set<string>([
  "rss",
  "feed",
  "atom",
  "atom.xml",
  "rss.xml",
  "feed.xml",
  "index.xml"
])

const VALID_SOURCE_TYPES = new Set<SourceType>(["rss", "site", "forum"])

const TRAILING_PUNCTUATION_CHARS = new Set<string>([
  ".",
  ",",
  ";",
  ":",
  "!",
  "?",
  '"',
  "]",
  ">",
  "'",
  "`"
])

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

export const sanitizeHttpUrl = (raw: unknown): string | null => {
  if (typeof raw !== "string") return null
  const trimmed = raw.trim()
  if (!trimmed || hasControlChar(trimmed)) return null

  let parsed: URL
  try {
    parsed = new URL(trimmed)
  } catch {
    return null
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return null
  }
  if (!parsed.hostname || parsed.hostname.trim().length === 0) {
    return null
  }
  return trimmed
}

export const normalizeFeedUrlForComparison = (rawUrl: string): string => {
  const trimmed = typeof rawUrl === "string" ? rawUrl.trim() : ""
  if (!trimmed) return ""

  try {
    const parsed = new URL(trimmed)
    const pathname =
      parsed.pathname !== "/"
        ? parsed.pathname.replace(/\/+$/, "") || "/"
        : "/"
    return `${parsed.protocol}//${parsed.host}${pathname}${parsed.search}`
  } catch {
    return trimmed.split("#")[0].replace(/\/+$/, "").toLowerCase()
  }
}

export const deriveFallbackFeedName = (resolvedUrl: string): string => {
  let parsed: URL
  try {
    parsed = new URL(resolvedUrl)
  } catch {
    return resolvedUrl.trim() || "Feed"
  }

  const host = parsed.hostname.replace(/^www\./i, "")
  const segments = parsed.pathname
    .split("/")
    .map((segment) => segment.trim())
    .filter(Boolean)
  const firstSegment = segments[0]

  if (
    firstSegment &&
    !GENERIC_FEED_PATH_SEGMENTS.has(firstSegment.toLowerCase())
  ) {
    try {
      return `${host}/${decodeURIComponent(firstSegment)}`
    } catch {
      return `${host}/${firstSegment}`
    }
  }

  return host || resolvedUrl
}

const buildNormalizedUrlSet = (urls: Iterable<string>): Set<string> => {
  const normalized = new Set<string>()
  for (const url of urls) {
    if (typeof url !== "string" || !url.trim()) continue
    normalized.add(normalizeFeedUrlForComparison(url))
  }
  return normalized
}

const parseJsonIfString = (value: unknown): unknown => {
  if (typeof value !== "string") return value
  const trimmed = value.trim()
  if (!trimmed) return null
  try {
    return JSON.parse(trimmed)
  } catch {
    return null
  }
}

const unwrapPayloadDeep = (rawPayload: unknown): Record<string, unknown> | null => {
  let current: unknown = parseJsonIfString(rawPayload)
  for (let depth = 0; depth < 3; depth += 1) {
    if (!isRecord(current)) return null
    const unwrapped = parseJsonIfString(unwrapMcpToolResult(current))
    if (!isRecord(unwrapped) || unwrapped === current) {
      return isRecord(unwrapped) ? unwrapped : current
    }
    current = unwrapped
  }
  return isRecord(current) ? current : null
}

const collectUniqueHttpUrls = (sources: unknown[]): string[] => {
  const seen = new Set<string>()
  const result: string[] = []
  for (const list of sources) {
    if (!Array.isArray(list)) continue
    for (const raw of list) {
      const sanitized = sanitizeHttpUrl(raw)
      if (!sanitized) continue
      const normalized = normalizeFeedUrlForComparison(sanitized)
      if (seen.has(normalized)) continue
      seen.add(normalized)
      result.push(sanitized)
    }
  }
  return result
}

const extractHeadlines = (items: unknown[]): VerifiedFeedSampleHeadline[] => {
  const headlines: VerifiedFeedSampleHeadline[] = []
  for (const entry of items) {
    if (!isRecord(entry)) continue
    const title = typeof entry.title === "string" ? entry.title.trim() : ""
    if (!title) continue
    const published =
      typeof entry.published === "string" && entry.published.trim().length > 0
        ? entry.published.trim()
        : typeof entry.published_at === "string" &&
            entry.published_at.trim().length > 0
          ? entry.published_at.trim()
          : null
    headlines.push({
      title,
      url: sanitizeHttpUrl(entry.url),
      published
    })
    if (headlines.length >= 3) break
  }
  return headlines
}

const extractFromNormalizedRecord = (
  payload: Record<string, unknown> | null,
  existingUrls: Iterable<string>
): VerifiedFeedExtractionResult => {
  if (!payload) {
    return { verified: [], discoveredFeeds: [] }
  }

  const diagnostics = isRecord(payload.diagnostics) ? payload.diagnostics : null
  const discoveredFeeds = collectUniqueHttpUrls([
    payload.discovered_feeds,
    diagnostics?.suggested_feed_urls
  ])

  const resolvedUrl =
    sanitizeHttpUrl(payload.resolved_url) ?? sanitizeHttpUrl(payload.url)
  const items = Array.isArray(payload.items) ? payload.items : []
  const fetchError =
    typeof diagnostics?.fetch_error === "string"
      ? diagnostics.fetch_error.trim()
      : ""

  if (!resolvedUrl || items.length === 0 || fetchError.length > 0) {
    return { verified: [], discoveredFeeds }
  }

  const rawFeedTitle =
    typeof payload.feed_title === "string" ? payload.feed_title.trim() : ""
  const feedTitle = rawFeedTitle.length > 0 ? rawFeedTitle : null
  const sourceType =
    typeof payload.source_type === "string" &&
    VALID_SOURCE_TYPES.has(payload.source_type as SourceType)
      ? (payload.source_type as SourceType)
      : "rss"

  const trackedSet = buildNormalizedUrlSet(existingUrls)
  const alreadyTracked = trackedSet.has(
    normalizeFeedUrlForComparison(resolvedUrl)
  )

  return {
    verified: [
      {
        resolvedUrl,
        sourceType,
        suggestedName: feedTitle ?? deriveFallbackFeedName(resolvedUrl),
        feedTitle,
        itemCount: items.length,
        headlines: extractHeadlines(items),
        alreadyTracked
      }
    ],
    discoveredFeeds
  }
}

export const extractVerifiedFeedsFromToolResult = (
  rawPayload: unknown,
  existingUrls: Iterable<string>
): VerifiedFeedExtractionResult => {
  const payload = unwrapPayloadDeep(rawPayload)
  return extractFromNormalizedRecord(payload, existingUrls)
}

export const extractVerifiedFeedsFromDraftPreview = (
  url: string,
  sourceType: SourceType,
  preview: JobPreviewResult,
  existingUrls: Iterable<string>
): VerifiedFeedExtractionResult => {
  return extractFromNormalizedRecord(
    {
      resolved_url: url,
      source_type: sourceType,
      feed_title: preview?.feed_title ?? null,
      items: Array.isArray(preview?.items) ? preview.items : [],
      diagnostics: preview?.diagnostics ?? null,
      discovered_feeds: preview?.diagnostics?.suggested_feed_urls ?? []
    },
    existingUrls
  )
}

export const mergeVerifiedFeedCandidates = (
  existing: VerifiedFeedCandidate[],
  incoming: VerifiedFeedCandidate[],
  trackedUrls: Iterable<string>
): VerifiedFeedCandidate[] => {
  const trackedSet = buildNormalizedUrlSet(trackedUrls)
  const merged: VerifiedFeedCandidate[] = []
  const indexByKey = new Map<string, number>()

  const upsert = (candidate: VerifiedFeedCandidate) => {
    const key = normalizeFeedUrlForComparison(candidate.resolvedUrl)
    const alreadyTracked = trackedSet.has(key)
    const existingIndex = indexByKey.get(key)

    if (existingIndex === undefined) {
      indexByKey.set(key, merged.length)
      merged.push({
        ...candidate,
        alreadyTracked
      })
      return
    }

    const previous = merged[existingIndex]
    const added =
      previous.added || candidate.added
        ? true
        : (previous.added ?? candidate.added)
    const adding =
      previous.adding || candidate.adding
        ? true
        : (previous.adding ?? candidate.adding)

    merged[existingIndex] = {
      ...candidate,
      alreadyTracked,
      ...(added !== undefined ? { added } : {}),
      ...(adding !== undefined ? { adding } : {})
    }
  }

  for (const item of existing) {
    upsert(item)
  }
  for (const item of incoming) {
    upsert(item)
  }

  return merged
}

const stripTrailingUrlPunctuation = (raw: string): string => {
  let value = raw
  while (value.length > 0) {
    const last = value[value.length - 1]
    if (TRAILING_PUNCTUATION_CHARS.has(last)) {
      value = value.slice(0, -1)
      continue
    }
    if (last === ")") {
      const openCount = (value.match(/\(/g) ?? []).length
      const closeCount = (value.match(/\)/g) ?? []).length
      if (closeCount > openCount) {
        value = value.slice(0, -1)
        continue
      }
    }
    break
  }
  return value
}

export const extractUntestedProseUrls = (
  text: string,
  excludeUrls: Iterable<string>
): string[] => {
  if (typeof text !== "string" || !text.trim()) {
    return []
  }

  const excludedSet = buildNormalizedUrlSet(excludeUrls)
  const seen = new Set<string>()
  const result: string[] = []

  const urlTokenRegex =
    /\[[^\]]*\]\(([^()\s]*(?:\([^()\s]*\)[^()\s]*)*)(?:\s+["'][^"']*["'])?\)|https?:\/\/[^\s<>"'`]+/g

  for (const match of text.matchAll(urlTokenRegex)) {
    const rawCandidate = match[1] ?? match[0]
    const cleaned = stripTrailingUrlPunctuation(rawCandidate)
    const sanitized = sanitizeHttpUrl(cleaned)
    if (!sanitized) continue

    const normalized = normalizeFeedUrlForComparison(sanitized)
    if (excludedSet.has(normalized) || seen.has(normalized)) {
      continue
    }
    seen.add(normalized)
    result.push(sanitized)
  }

  return result
}
