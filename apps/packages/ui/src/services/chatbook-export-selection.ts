import { bgRequest } from "@/services/background-proxy"
import type { ClientPath } from "@/services/tldw/openapi-guard"
import { appendPathQuery } from "@/services/tldw/path-utils"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"

type Row = { id?: string | number; name?: string; document_id?: string | number }
type RowField =
  | "items"
  | "chats"
  | "notes"
  | "data"
  | "results"
  | "documents"
  | "world_books"
  | "dictionaries"
type Pagination = {
  total?: number | null
  total_items?: number
  total_pages?: number
  has_more?: boolean
  next_cursor?: string | null
  next_offset?: number | null
}
type Listing = Partial<Record<RowField, Row[]>> &
  Pagination & {
    pagination?: Pagination
    skipped_count?: number
  }

const sources = {
  conversation: { path: "/api/v1/chats/", field: "chats", mode: "offset", limit: 200 },
  note: { path: "/api/v1/notes/", field: "notes", mode: "offset", limit: 1000 },
  character: { path: "/api/v1/characters/", field: "items", mode: "offset", limit: 200 },
  media: { path: "/api/v1/media/", field: "items", mode: "page", limit: 200 },
  prompt: { path: "/api/v1/prompts", field: "items", mode: "page", limit: 100 },
  evaluation: { path: "/api/v1/evaluations/", field: "data", mode: "cursor", limit: 100 },
  generated_document: {
    path: "/api/v1/chat/documents",
    field: "documents",
    mode: "offset",
    limit: 200
  },
  world_book: {
    path: "/api/v1/characters/world-books",
    field: "world_books",
    mode: "single",
    limit: 0
  },
  dictionary: { path: "/api/v1/chat/dictionaries", field: "dictionaries", mode: "single", limit: 0 }
} as const satisfies Record<
  string,
  {
    path: ClientPath
    field: RowField
    mode: "offset" | "page" | "cursor" | "single"
    limit: number
  }
>

/** Resolve a selective export before its allowlist is sent to the server. */
export async function collectExportIds(
  type: keyof typeof sources,
  incompleteMessage: string
): Promise<string[]> {
  const source = sources[type]
  const ids = new Set<string>()
  const seenCursors = new Set<string>()
  let cursor: string | undefined
  let offset = 0
  let page = 1
  let expectedTotal: number | undefined

  while (true) {
    let query: string
    switch (source.mode) {
      case "offset":
        query = `?limit=${source.limit}&offset=${offset}`
        break
      case "cursor":
        query = `?limit=${source.limit}`
        if (cursor) query += `&after=${encodeURIComponent(cursor)}`
        break
      case "page":
        query = `?page=${page}&${type === "media" ? "results_per_page" : "per_page"}=${source.limit}`
        break
      case "single":
        query = type === "world_book" ? "?include_disabled=true" : "?include_inactive=true"
        break
    }

    const response = await bgRequest<Listing | Row[]>({
      path: appendPathQuery(source.path, query),
      method: "GET"
    }).catch((cause: unknown) => {
      const detail = sanitizeServerErrorMessage(cause, "")
      throw new Error(detail ? `${incompleteMessage} ${detail}` : incompleteMessage, { cause })
    })
    const data = Array.isArray(response) ? undefined : response
    const rows = Array.isArray(response)
      ? response
      : (data?.[source.field] ?? data?.items ?? data?.results ?? data?.data)
    if (!Array.isArray(rows) || data?.skipped_count) throw new Error(incompleteMessage)

    const previousSize = ids.size
    for (const row of rows) {
      const id =
        row?.id ??
        (type === "prompt"
          ? row?.name
          : type === "generated_document"
            ? row?.document_id
            : undefined)
      if ((typeof id !== "string" && typeof id !== "number") || String(id).trim() === "")
        throw new Error(incompleteMessage)
      ids.add(String(id))
    }

    const meta = data?.pagination
    const total = meta?.total ?? meta?.total_items ?? data?.total ?? data?.total_items
    if (total != null) {
      if (expectedTotal != null && total !== expectedTotal) throw new Error(incompleteMessage)
      expectedTotal = total
    }
    const hasMore = meta?.has_more ?? data?.has_more
    if (source.mode === "cursor") {
      const next = meta?.next_cursor ?? data?.next_cursor
      if (next) {
        if (hasMore === false || ids.size === previousSize || seenCursors.has(next))
          throw new Error(incompleteMessage)
        seenCursors.add(next)
        cursor = next
        continue
      }
      if (hasMore || (hasMore == null && rows.length >= source.limit))
        throw new Error(incompleteMessage)
    } else if (source.mode === "single") {
      if (hasMore) throw new Error(incompleteMessage)
    } else {
      const totalPages = meta?.total_pages ?? data?.total_pages
      const moreRows =
        expectedTotal != null ? ids.size < expectedTotal : rows.length >= source.limit
      const more = hasMore ?? (totalPages != null ? page < totalPages : moreRows)
      if (more) {
        if (ids.size === previousSize) throw new Error(incompleteMessage)
        if (source.mode === "offset") {
          const next = meta?.next_offset ?? data?.next_offset ?? offset + rows.length
          if (!Number.isSafeInteger(next) || next <= offset) throw new Error(incompleteMessage)
          offset = next
        } else {
          page += 1
        }
        continue
      }
    }
    if (expectedTotal != null && ids.size < expectedTotal) throw new Error(incompleteMessage)
    return [...ids]
  }
}
