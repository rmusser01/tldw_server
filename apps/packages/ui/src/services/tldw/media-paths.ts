import { bgRequest, bgStream } from "@/services/background-proxy"
import { requestScopeFields, type ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import { tldwClient } from "./TldwApiClient"
import type {
  AllowedPath,
  ClientPathRuntime,
  ClientPathRuntimeWithQuery
} from "./openapi-guard"

export const MEDIA_INGEST_JOBS_EVENTS_STREAM_PATH: ClientPathRuntime =
  "/api/v1/media/ingest/jobs/events/stream"

export const MEDIA_EMBEDDINGS_SEARCH_PATH: ClientPathRuntime =
  "/api/v1/media/embeddings/search"

export const MEDIA_COLLECTIONS_PATH: ClientPathRuntime =
  "/api/v1/media/collections"

export function mediaCollectionsListPath(
  page = 1,
  size = 100
): ClientPathRuntimeWithQuery {
  return `/api/v1/media/collections?page=${Math.trunc(page)}&size=${Math.trunc(size)}`
}

export function mediaCollectionPath(
  collectionId: string | number
): ClientPathRuntime {
  return `/api/v1/media/collections/${encodeURIComponent(String(collectionId))}`
}

export function mediaCollectionItemsPath(
  collectionId: string | number
): ClientPathRuntime {
  return `/api/v1/media/collections/${encodeURIComponent(String(collectionId))}/items`
}

export function mediaCollectionItemPath(
  collectionId: string | number,
  itemId: string | number
): ClientPathRuntime {
  return `/api/v1/media/collections/${encodeURIComponent(String(collectionId))}/items/${encodeURIComponent(String(itemId))}`
}

export function mediaAnnotatedFilePath(
  mediaId: string | number
): ClientPathRuntime {
  return `/api/v1/media/${encodeURIComponent(String(mediaId))}/annotated-file`
}

export function mediaFilePath(mediaId: string | number): ClientPathRuntime {
  return `/api/v1/media/${encodeURIComponent(String(mediaId))}/file`
}

export function mediaFileTokenPath(mediaId: string | number): AllowedPath {
  return `/api/v1/media/${encodeURIComponent(String(mediaId))}/file-token`
}

export function mediaVersionDetailPath(
  mediaId: string | number,
  versionNumber: string | number,
  includeContent = true
): ClientPathRuntimeWithQuery {
  return `/api/v1/media/${encodeURIComponent(String(mediaId))}/versions/${encodeURIComponent(String(versionNumber))}?include_content=${includeContent ? "true" : "false"}`
}

export function watchlistSourcePath(
  sourceId: string | number
): ClientPathRuntime {
  return `/api/v1/watchlists/sources/${encodeURIComponent(String(sourceId))}`
}

export interface LinkedDocumentChatItem {
  id: string
  title: string | null
  last_modified: string
}

export async function resolveMediaServerUrl(pathOrUrl: string): Promise<string> {
  const trimmed = String(pathOrUrl || "").trim()
  if (!trimmed) return ""
  if (/^https?:\/\//i.test(trimmed)) return trimmed
  try {
    const getConfig = (tldwClient as any)?.getConfig
    if (typeof getConfig === "function") {
      const cfg = await getConfig.call(tldwClient)
      const base = typeof cfg?.serverUrl === "string" ? cfg.serverUrl.trim().replace(/\/+$/, "") : ""
      if (base && /^https?:\/\//i.test(base)) {
        return trimmed.startsWith("/") ? `${base}${trimmed}` : `${base}/${trimmed}`
      }
    }
  } catch {
    // Fall back to relative path when config is unavailable (e.g. same-origin web or unit test)
  }
  return trimmed
}

export async function fetchAnnotatedMediaPdf(
  mediaId: string | number
): Promise<ArrayBuffer | null> {
  const buffer = await bgRequest<ArrayBuffer>({
    path: mediaAnnotatedFilePath(mediaId),
    method: "GET",
    responseType: "arrayBuffer"
  })
  if (buffer instanceof ArrayBuffer) return buffer
  if (buffer && (buffer as any).buffer instanceof ArrayBuffer) {
    return (buffer as any).buffer
  }
  return null
}

export async function* streamMediaIngestJobEvents(options?: {
  requestScope?: ServicePromptRequestScope
  signal?: AbortSignal
}): AsyncGenerator<string> {
  if (typeof bgStream !== "function") return
  const scoped = requestScopeFields(options?.requestScope)
  for await (const chunk of bgStream({
    path: MEDIA_INGEST_JOBS_EVENTS_STREAM_PATH,
    method: "GET",
    ...scoped,
    headers: {
      Accept: "text/event-stream",
      ...scoped.headers
    },
    abortSignal: options?.signal
  })) {
    if (typeof chunk === "string") {
      yield chunk
    }
  }
}

export async function fetchLinkedDocumentChats(
  mediaId: number,
  mediaUuid: string,
  options?: { limit?: number; offset?: number; signal?: AbortSignal }
): Promise<LinkedDocumentChatItem[]> {
  const limit = Math.trunc(options?.limit ?? 10)
  const offset = Math.trunc(options?.offset ?? 0)
  const path: ClientPathRuntimeWithQuery = `/api/v1/media/${encodeURIComponent(String(mediaId))}/chat-conversations?media_uuid=${encodeURIComponent(mediaUuid)}&limit=${limit}&offset=${offset}`
  const page = await bgRequest<{ items?: LinkedDocumentChatItem[] }>({
    path,
    method: "GET",
    abortSignal: options?.signal
  })
  return Array.isArray(page?.items) ? page.items : []
}
