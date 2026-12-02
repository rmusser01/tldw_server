import { getTldwServerURL } from "@/services/tldw-server"
import { buildTldwApiError } from "@/services/tldw/api-error"
import { fetchWithTldwAuth } from "@/services/tldw/auth-fetch"
import type { ClientPathRuntime } from "@/services/tldw/openapi-guard"

type ChatbookLink = { link_id: number; name: string; owner_user_id: number }
type ChatbookPreview = { name: string; description: string; content_counts: Record<string, number> }

async function read(path: ClientPathRuntime, signal: AbortSignal) {
  const server = await getTldwServerURL()
  return fetchWithTldwAuth(`${server}${path}`, { signal, cache: "no-store" })
}

export async function listLinkedChatbooks(signal: AbortSignal): Promise<{ items: ChatbookLink[] }> {
  const response = await read("/api/v1/sharing/linked-chatbooks", signal)
  if (response.status === 404) return { items: [] }
  if (!response.ok) throw await buildTldwApiError(response)
  return response.json()
}

export async function readLinkedChatbook(linkId: number, signal: AbortSignal): Promise<ChatbookPreview> {
  const response = await read(`/api/v1/sharing/linked-chatbooks/${linkId}/preview`, signal)
  if (!response.ok) throw await buildTldwApiError(response)
  return response.json()
}
