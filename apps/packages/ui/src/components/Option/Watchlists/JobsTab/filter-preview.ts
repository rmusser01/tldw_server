import type {
  FilterAction,
  FilterType,
  PreviewItem,
  WatchlistFilter
} from "@/types/watchlists"

type FilterWithIndex = {
  filter: WatchlistFilter
  index: number
}

export interface EvaluatedPreviewItem extends PreviewItem {
  preview_decision: "ingest" | "filtered" | "depends"
  preview_action: FilterAction | null
  preview_filter_key: string | null
  preview_filter_type: FilterType | null
  preview_flagged: boolean
}

export interface FilterPreviewOutcome {
  items: EvaluatedPreviewItem[]
  total: number
  ingestable: number
  filtered: number
  dependent?: number
}

const normalize = (value: string | null | undefined): string =>
  String(value || "").trim().toLowerCase()

const toStringArray = (value: unknown): string[] => {
  if (!Array.isArray(value)) return []
  return value
    .map((entry) => (typeof entry === "string" ? entry.trim() : ""))
    .filter((entry) => entry.length > 0)
}

const INLINE_PY_FLAGS_REGEX = /^\(\?([imsx]+)\)/

export const normalizeJsRegexInput = (
  pattern: unknown,
  flags: unknown
): { pattern: string; flags: string } => {
  let normalizedPattern = typeof pattern === "string" ? pattern.trim() : ""
  let normalizedFlags = typeof flags === "string" ? flags.trim() : ""

  const inlineMatch = normalizedPattern.match(INLINE_PY_FLAGS_REGEX)
  if (inlineMatch) {
    normalizedPattern = normalizedPattern.slice(inlineMatch[0].length)
    for (const ch of inlineMatch[1]) {
      if ((ch === "i" || ch === "m" || ch === "s") && !normalizedFlags.includes(ch)) {
        normalizedFlags += ch
      }
    }
  }

  return {
    pattern: normalizedPattern,
    flags: normalizedFlags.replace(/[^dgimsuvy]/g, "")
  }
}

const safeRegex = (pattern: unknown, flags: unknown): RegExp | null => {
  const normalized = normalizeJsRegexInput(pattern, flags)
  if (!normalized.pattern) return null
  try {
    return new RegExp(normalized.pattern, normalized.flags || "i")
  } catch {
    return null
  }
}

const parseDate = (value: unknown): number | null => {
  if (typeof value !== "string" || !value.trim()) return null
  const parsed = Date.parse(value)
  return Number.isFinite(parsed) ? parsed : null
}

const resolveFilterKey = (entry: FilterWithIndex): string => {
  const raw = entry.filter.value as Record<string, unknown>
  const explicitKey = raw.key
  if (typeof explicitKey === "string" && explicitKey.trim().length > 0) {
    return explicitKey.trim()
  }
  return `filter_${entry.index + 1}`
}

const matchesFilter = (entry: FilterWithIndex, item: PreviewItem): boolean => {
  const { filter } = entry
  const value = (filter.value || {}) as Record<string, unknown>
  const itemRecord = item as unknown as Record<string, unknown>

  if (filter.type === "all") return true
  const fields = toStringArray(value.fields)
  const names = fields.length ? fields : typeof value.field === "string" && value.field
    ? [value.field] : ["title", "summary", "content", "author"]
  const texts = names.map((field) => String(itemRecord[field] ?? ""))

  if (filter.type === "keyword") {
    const corpus = texts.join("\n").toLowerCase()
    const keywords = toStringArray(value.keywords).map((keyword) => keyword.toLowerCase())
    if (keywords.length === 0) return false
    const mode = String(value.match || "any").toLowerCase()
    return mode === "all"
      ? keywords.every((keyword) => corpus.includes(keyword))
      : keywords.some((keyword) => corpus.includes(keyword))
  }

  if (filter.type === "author") {
    const author = normalize(itemRecord.author as string | undefined)
    const names = toStringArray(value.names)
    if (!author || names.length === 0) return false
    const matches = (name: string) => author.includes(name.toLowerCase())
    return value.match === "all" ? names.every(matches) : names.some(matches)
  }

  if (filter.type === "regex") {
    const regex = safeRegex(value.pattern, value.flags)
    if (!regex) return false
    return texts.some((text) => regex.test(text))
  }

  if (filter.type === "date_range") {
    const publishedAt = parseDate(item.published_at)
    if (publishedAt == null) return false
    const since = parseDate(value.since || value.start || value.start_date)
    const until = parseDate(value.until || value.end || value.end_date)
    if (since != null && publishedAt < since) return false
    if (until != null && publishedAt > until) return false
    return since != null || until != null
  }

  return false
}

const orderFilters = (filters: WatchlistFilter[]): FilterWithIndex[] =>
  filters
    .map((filter, index) => ({ filter, index }))
    .filter((entry) => entry.filter.is_active !== false)
    .sort((a, b) => {
      const priorityA = typeof a.filter.priority === "number" ? a.filter.priority : 0
      const priorityB = typeof b.filter.priority === "number" ? b.filter.priority : 0
      if (priorityA === priorityB) return a.index - b.index
      return priorityB - priorityA
    })

export interface EvaluatePreviewOptions {
  requireInclude?: boolean | null
}

export const evaluatePreviewItems = (
  items: PreviewItem[],
  filters: WatchlistFilter[],
  { requireInclude }: EvaluatePreviewOptions = {}
): FilterPreviewOutcome => {
  const ordered = orderFilters(filters)
  // The pipeline counts even disabled includes for gating but skips them when matching.
  const hasIncludes = filters.some((filter) => filter.action === "include")
  const evaluatedItems = items.map((item): EvaluatedPreviewItem => {
    const matched = ordered.find((entry) => matchesFilter(entry, item))
    const action = matched?.filter.action ?? null
    let decision: EvaluatedPreviewItem["preview_decision"] = "ingest"
    if (action === "exclude") decision = "filtered"
    else if (action !== "include" && hasIncludes) {
      if (requireInclude == null) decision = "depends"
      else if (requireInclude) decision = "filtered"
    }

    return {
      ...item,
      preview_decision: decision,
      preview_action: action,
      preview_filter_key: matched ? resolveFilterKey(matched) : null,
      preview_filter_type: matched?.filter.type ?? null,
      preview_flagged: action === "flag"
    }
  })

  return {
    items: evaluatedItems,
    total: evaluatedItems.length,
    ingestable: evaluatedItems.filter((item) => item.preview_decision === "ingest").length,
    filtered: evaluatedItems.filter((item) => item.preview_decision === "filtered").length,
    dependent: evaluatedItems.filter((item) => item.preview_decision === "depends").length
  }
}
