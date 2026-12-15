import { tldwClient } from "@/services/tldw/TldwApiClient"

export const VIDEO_TOMBSTONE_KEY = "video_tombstone_v1" as const

export type VideoTombstoneV1 = {
  version: 1
  asset_id: string
  reason:
    | "ephemeral_not_saved"
    | "transfer_unsupported"
    | "expired"
    | "provider_unavailable"
  prompt_summary?: string
  duration_seconds?: number
  mime_type: string
  source_origin: string
  recoverable: false
}

export type ChatVideoGenerationRecord = {
  generation_id: string
  conversation_id?: string | null
  prompt: string
  duration_seconds: number
  aspect_ratio: string
  provider: string
  mime_type: string
  persistence_mode: "ephemeral" | "durable_copy"
  saved_copy_id: string | null
  status: string
  playback_url?: string | null
  [VIDEO_TOMBSTONE_KEY]: VideoTombstoneV1
}

export type LiveVideoSessionRecord = {
  session_id: string
  conversation_id?: string | null
  source: "camera" | "screen"
  state: "active" | "paused" | "stopped"
  video_muted: boolean
  ephemeral_only: true
  bytes_persisted: 0
  frames_processed: number
}

export const createChatVideoGeneration = async (input: {
  prompt: string
  duration_seconds?: number
  aspect_ratio?: "16:9" | "9:16" | "1:1" | "4:3"
  provider?: string
  conversation_id?: string | null
}): Promise<ChatVideoGenerationRecord> => {
  return tldwClient.request<ChatVideoGenerationRecord>({
    path: "/api/v1/videos/generations",
    method: "POST",
    body: input
  })
}

export const saveChatVideoCopy = async (
  generationId: string,
  options?: { title?: string; conversation_id?: string | null }
): Promise<ChatVideoGenerationRecord> => {
  return tldwClient.request<ChatVideoGenerationRecord>({
    path: `/api/v1/videos/generations/${encodeURIComponent(generationId)}/save-copy`,
    method: "POST",
    body: options ?? {}
  })
}

export const startLiveVideoSession = async (options?: {
  conversation_id?: string | null
  source?: "camera" | "screen"
}): Promise<LiveVideoSessionRecord> => {
  return tldwClient.request<LiveVideoSessionRecord>({
    path: "/api/v1/videos/live/sessions",
    method: "POST",
    body: {
      source: options?.source ?? "camera",
      ...(options?.conversation_id
        ? { conversation_id: options.conversation_id }
        : {})
    }
  })
}

export const controlLiveVideoSession = async (
  sessionId: string,
  action: "pause" | "resume" | "mute_video" | "unmute_video" | "stop"
): Promise<LiveVideoSessionRecord> => {
  return tldwClient.request<LiveVideoSessionRecord>({
    path: `/api/v1/videos/live/sessions/${encodeURIComponent(sessionId)}/control`,
    method: "POST",
    body: { action }
  })
}
