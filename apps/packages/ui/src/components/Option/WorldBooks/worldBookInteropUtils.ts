import { clampBulkPriority } from "./worldBookBulkActionUtils"
import { convertWorldInfoEntry, hasStandaloneWorldInfoFields, sourceEntries } from "./worldInfoEntries"

export type WorldBookImportFormat = "tldw" | "sillytavern" | "kobold" | "unknown"

export type NormalizedWorldBookImportPayload = {
  world_book: {
    name: string
    description?: string
    scan_depth?: number
    token_budget?: number
    recursive_scanning?: boolean
    enabled?: boolean
  }
  entries: Array<{
    keywords: string[]
    content: string
    priority?: number
    enabled?: boolean
    case_sensitive?: boolean
    regex_match?: boolean
    whole_word_match?: boolean
    appendable?: boolean
    recursive_scanning?: boolean
    group?: string
    metadata?: Record<string, unknown>
  }>
}

export type WorldBookImportConversionResult = {
  format: WorldBookImportFormat
  payload?: NormalizedWorldBookImportPayload
  warnings: string[]
  error?: string
  summary?: { enabled: number; disabled: number; skipped: number }
}

export const WORLD_BOOK_IMPORT_MERGE_HELP_TEXT =
  "When enabled, if a world book with the same name already exists, imported entries are added to it. Existing entries are not removed or modified."

const isRecord = (value: unknown): value is Record<string, any> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const toKeywordList = (value: unknown): string[] => {
  if (Array.isArray(value)) {
    return value.map((item) => String(item || "").trim()).filter(Boolean)
  }
  if (typeof value === "string") {
    return value
      .split(",")
      .map((part) => part.trim())
      .filter(Boolean)
  }
  return []
}

const normalizeWorldBookDefaults = (
  worldBook: Record<string, any>,
  fallbackName: string
): NormalizedWorldBookImportPayload["world_book"] => {
  const name = String(worldBook?.name || "").trim() || fallbackName
  return {
    name,
    description:
      typeof worldBook?.description === "string" ? worldBook.description : undefined,
    scan_depth:
      typeof worldBook?.scan_depth === "number" && Number.isFinite(worldBook.scan_depth)
        ? worldBook.scan_depth
        : 3,
    token_budget:
      typeof worldBook?.token_budget === "number" && Number.isFinite(worldBook.token_budget)
        ? worldBook.token_budget
        : 500,
    recursive_scanning:
      typeof worldBook?.recursive_scanning === "boolean"
        ? worldBook.recursive_scanning
        : false,
    enabled: typeof worldBook?.enabled === "boolean" ? worldBook.enabled : true
  }
}

const normalizeEntryPayload = (entry: Record<string, any>): NormalizedWorldBookImportPayload["entries"][number] | null => {
  const keywords = toKeywordList(entry?.keywords)
  const content = typeof entry?.content === "string" ? entry.content : String(entry?.content || "")
  if (keywords.length === 0 || !content.trim()) return null

  return {
    keywords,
    content,
    priority: clampBulkPriority(entry?.priority, 50),
    enabled: typeof entry?.enabled === "boolean" ? entry.enabled : true,
    case_sensitive: Boolean(entry?.case_sensitive),
    regex_match: Boolean(entry?.regex_match),
    whole_word_match:
      typeof entry?.whole_word_match === "boolean" ? entry.whole_word_match : true,
    appendable: typeof entry.appendable === "boolean" ? entry.appendable : undefined,
    recursive_scanning: typeof entry.recursive_scanning === "boolean" ? entry.recursive_scanning : undefined,
    group: typeof entry.group === "string" ? entry.group : undefined,
    metadata: isRecord(entry.metadata) ? entry.metadata : undefined
  }
}

export const detectWorldBookImportFormat = (raw: unknown): WorldBookImportFormat => {
  if (!isRecord(raw)) return "unknown"

  if (isRecord(raw.world_book) && Array.isArray(raw.entries)) return "tldw"

  const dataNode = isRecord(raw.data) ? raw.data : null
  const sillyBook = isRecord(dataNode?.character_book)
    ? dataNode?.character_book
    : isRecord(raw.character_book)
      ? raw.character_book
      : null
  if (
    sillyBook &&
    (Array.isArray(sillyBook.entries) || isRecord(sillyBook.entries))
  ) {
    return "sillytavern"
  }

  if (isRecord(raw.world_info) && (isRecord(raw.world_info.entries) || Array.isArray(raw.world_info.entries))) {
    return "kobold"
  }

  if (Array.isArray(raw.entries) && raw.entries.some((entry) => isRecord(entry) && "keywords" in entry)) {
    return "tldw"
  }
  if (sourceEntries(raw.entries).some(hasStandaloneWorldInfoFields)) return "sillytavern"
  if (sourceEntries(raw.entries).some((entry) =>
    isRecord(entry) && ("key" in entry || "keys" in entry || "keyword" in entry)
  )) return "kobold"

  return "unknown"
}

const recognizedBookFields = new Set([
  "name", "description", "entries", "enabled", "scan_depth", "token_budget", "recursive_scanning",
  "extensions", "originalData"
])

export const convertWorldBookImport = (raw: unknown, fileName?: string): WorldBookImportConversionResult => {
  const warnings: string[] = []
  const format = detectWorldBookImportFormat(raw)
  if (!isRecord(raw) || format === "unknown") {
    return {
      format: "unknown",
      warnings: [],
      error: "Unsupported import format. Expected tldw, SillyTavern, or Kobold JSON."
    }
  }

  if (format === "tldw") {
    const nativeEntries = Array.isArray(raw.entries) ? raw.entries : []
    const normalizedEntries = nativeEntries
      .map((entry, index) => {
        const normalized = isRecord(entry) ? normalizeEntryPayload(entry) : null
        if (!normalized) {
          warnings.push(`Skipped entry ${index + 1}. Missing keywords or content.`)
        }
        return normalized
      })
      .filter((entry): entry is NonNullable<typeof entry> => entry != null)
    const worldBookSource = isRecord(raw.world_book) ? raw.world_book : raw
    const worldBook = normalizeWorldBookDefaults(worldBookSource, "Imported World Book")
    return {
      format,
      warnings,
      payload: {
        world_book: worldBook,
        entries: normalizedEntries
      }
    }
  }

  const isST = format === "sillytavern"
  const source = isST
    ? raw.data?.character_book ?? raw.character_book ?? raw
    : raw.world_info ?? raw
  if (!isST && !isRecord(raw.world_info)) {
    warnings.push("The file has no format marker. Kobold World Info is inferred from its keyword fields.")
  }
  const bookRestrictions: string[] = []
  if (isST && source.scan_depth != null) {
    bookRestrictions.push("book scan depth limits message history in SillyTavern and matched entries here")
  }
  if (source.enabled === false) bookRestrictions.push("the source book is disabled")
  if (isST) {
    for (const field of Object.keys(source)) {
      if (!recognizedBookFields.has(field)) bookRestrictions.push(`unsupported book field ${field}`)
    }
    if (isRecord(source.extensions)) {
      for (const field of Object.keys(source.extensions)) bookRestrictions.push(`book extension ${field}`)
    } else if (source.extensions != null) {
      bookRestrictions.push("unreadable book extensions")
    }
  }
  const originalEntries = sourceEntries(source.entries)
  const entries = originalEntries
    .map((entry, index) => convertWorldInfoEntry(entry, index, format, warnings, bookRestrictions))
    .filter((entry): entry is NonNullable<typeof entry> => entry != null)
  const worldBook = normalizeWorldBookDefaults(
    {
      name: source.name || raw.data?.name || raw.name || fileName?.replace(/\.json$/i, ""),
      description: source.description || (isST ? "Imported from SillyTavern" : "Imported from Kobold World Info"),
      token_budget: source.token_budget,
      recursive_scanning: source.recursive_scanning,
      enabled: source.enabled
    },
    isST ? "Imported SillyTavern Lorebook" : "Imported Kobold World Info"
  )
  const enabled = entries.filter((entry) => entry.enabled).length
  return {
    format,
    warnings,
    payload: { world_book: worldBook, entries },
    summary: { enabled, disabled: entries.length - enabled, skipped: originalEntries.length - entries.length }
  }
}

export const getWorldBookImportFormatLabel = (format: WorldBookImportFormat): string => {
  if (format === "tldw") return "tldw JSON"
  if (format === "sillytavern") return "SillyTavern"
  if (format === "kobold") return "Kobold World Info"
  return "Unknown"
}

export const getWorldBookImportJsonErrorMessage = (error: unknown): string => {
  const message = String((error as any)?.message || "").toLowerCase()
  if (message.includes("unexpected end")) {
    return "File is not valid JSON (it appears truncated)."
  }
  if (message.includes("unexpected token")) {
    return "File is not valid JSON (check for trailing commas or invalid characters)."
  }
  return "File is not valid JSON."
}

export const validateWorldBookImportConversion = (
  raw: unknown,
  conversion: WorldBookImportConversionResult
): string | null => {
  if (isRecord(raw)) {
    const hasWorldBookField = isRecord(raw.world_book)
    const looksLikeNativeEntriesWithoutWorldBook =
      !hasWorldBookField &&
      Array.isArray(raw.entries) &&
      raw.entries.some((entry) => isRecord(entry) && "keywords" in entry)

    if (looksLikeNativeEntriesWithoutWorldBook) {
      return "File is missing the 'world_book' field."
    }
  }

  if (!conversion.payload) {
    if (isRecord(raw)) {
      const hasWorldBookField = isRecord(raw.world_book)
      const hasSillyTavernShape =
        (isRecord(raw.data) && isRecord((raw.data as any).character_book)) ||
        isRecord(raw.character_book)
      const hasKoboldShape = isRecord(raw.world_info)

      if (!hasWorldBookField && !hasSillyTavernShape && !hasKoboldShape) {
        return "File is missing the 'world_book' field."
      }
    }
    return conversion.error || "Unsupported import format. Expected tldw, SillyTavern, or Kobold JSON."
  }

  const name = String(conversion.payload?.world_book?.name || "").trim()
  if (!name) {
    return "File is missing world_book.name."
  }

  const entries = Array.isArray(conversion.payload?.entries)
    ? conversion.payload.entries
    : []
  if (entries.length === 0) {
    return "File is missing entries (found 0 entries)."
  }

  return null
}
