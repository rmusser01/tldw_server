import React from "react"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type {
  ChatVideoGenerationRecord,
  LiveVideoSessionRecord,
  VideoTombstoneV1
} from "@/services/chat-video-client"
import { safeExternalUrl } from "@/utils/safe-external-url"

const liveVideoActionClass =
  "min-h-8 rounded-lg border border-border bg-surface px-2 py-1 text-control text-text hover:bg-surface2 [@media(pointer:coarse)]:min-h-11"

export interface ChatVideoTombstoneCardProps {
  tombstone: VideoTombstoneV1
}

const TOMBSTONE_REASON_LABEL: Record<VideoTombstoneV1["reason"], string> = {
  ephemeral_not_saved: "Ephemeral preview not saved",
  transfer_unsupported: "Video unavailable after transfer",
  expired: "Generated video expired",
  provider_unavailable: "Video provider unavailable"
}

const isServerRelativeVideoMediaPath = (url: string): boolean => {
  const trimmed = url.trim()
  if (!trimmed.startsWith("/") || trimmed.startsWith("//")) return false
  return /^\/api\/v1\/videos\/(?:generations\/[^?#\s]+\/media|[^?#\s]+)/.test(
    trimmed
  )
}

export const ChatVideoTombstoneCard: React.FC<ChatVideoTombstoneCardProps> = ({
  tombstone
}) => (
  <div
    data-testid="video-tombstone-card"
    className="rounded-xl border border-border bg-surface2 p-3 text-caption text-text [overflow-wrap:anywhere]"
  >
    <div className="flex flex-wrap items-center justify-between gap-2">
      <span className="font-semibold text-text">
        {TOMBSTONE_REASON_LABEL[tombstone.reason]}
      </span>
      <span className="rounded border border-border bg-surface px-1.5 py-0.5 text-caption text-text-muted">
        {tombstone.mime_type}
      </span>
    </div>
    {tombstone.prompt_summary && (
      <p className="mt-1 text-text-muted">{tombstone.prompt_summary}</p>
    )}
    <div className="mt-1.5 flex flex-wrap gap-2 text-caption text-text-subtle">
      <span>Asset: {tombstone.asset_id}</span>
      {typeof tombstone.duration_seconds === "number" && (
        <span>Duration: {tombstone.duration_seconds}s</span>
      )}
    </div>
  </div>
)

export interface ChatVideoPlaybackCardProps {
  generation: ChatVideoGenerationRecord
  saving?: boolean
  onSaveCopy?: (generationId: string) => void
}

export const ChatVideoPlaybackCard: React.FC<ChatVideoPlaybackCardProps> = ({
  generation,
  saving = false,
  onSaveCopy
}) => {
  const isDurable = generation.persistence_mode === "durable_copy"
  const rawPlaybackUrl =
    typeof generation.playback_url === "string"
      ? generation.playback_url.trim()
      : ""
  const needsAuthBlobFetch = Boolean(
    rawPlaybackUrl && isServerRelativeVideoMediaPath(rawPlaybackUrl)
  )
  const sanitizedExternalUrl =
    !needsAuthBlobFetch && rawPlaybackUrl
      ? safeExternalUrl(rawPlaybackUrl)
      : undefined
  const hasUnsafeUrl = Boolean(
    rawPlaybackUrl && !needsAuthBlobFetch && !sanitizedExternalUrl
  )

  const [authBlobUrl, setAuthBlobUrl] = React.useState<string | null>(null)
  const [mediaLoading, setMediaLoading] = React.useState(false)
  const [mediaError, setMediaError] = React.useState<string | null>(null)

  React.useEffect(() => {
    if (!needsAuthBlobFetch || !rawPlaybackUrl) {
      setAuthBlobUrl(null)
      setMediaLoading(false)
      setMediaError(null)
      return
    }
    let cancelled = false
    let createdObjectUrl: string | null = null
    const controller = new AbortController()
    setMediaLoading(true)
    setMediaError(null)
    setAuthBlobUrl(null)

    void (async () => {
      try {
        const buffer = await tldwClient.request<ArrayBuffer | Uint8Array | Blob>({
          path: rawPlaybackUrl,
          method: "GET",
          responseType: "arrayBuffer",
          abortSignal: controller.signal
        })
        if (cancelled) return
        const blob =
          buffer instanceof Blob
            ? buffer
            : new Blob([buffer as BlobPart], {
                type: generation.mime_type || "video/mp4"
              })
        createdObjectUrl = URL.createObjectURL(blob)
        if (cancelled) {
          URL.revokeObjectURL(createdObjectUrl)
          createdObjectUrl = null
          return
        }
        setAuthBlobUrl(createdObjectUrl)
      } catch (error) {
        if (cancelled || controller.signal.aborted) return
        setMediaError(
          error instanceof Error && error.message.trim()
            ? error.message
            : "Video preview unavailable right now."
        )
      } finally {
        if (!cancelled) {
          setMediaLoading(false)
        }
      }
    })()

    return () => {
      cancelled = true
      controller.abort()
      if (createdObjectUrl) {
        URL.revokeObjectURL(createdObjectUrl)
        createdObjectUrl = null
      }
    }
  }, [generation.mime_type, needsAuthBlobFetch, rawPlaybackUrl])

  const resolvedVideoSrc = needsAuthBlobFetch
    ? authBlobUrl
    : sanitizedExternalUrl ?? null

  return (
    <div
      data-testid="chat-video-playback-card"
      className="space-y-2 rounded-xl border border-border bg-surface2 p-3 text-caption text-text [overflow-wrap:anywhere]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="min-w-0 font-medium text-text">
          {generation.prompt}
        </span>
        <span className="shrink-0 rounded border border-border bg-surface px-1.5 py-0.5 text-caption text-text-muted">
          {isDurable ? "Saved copy" : "Ephemeral preview"}
        </span>
      </div>
      {hasUnsafeUrl ? (
        <div
          data-testid="chat-video-unsafe-url"
          className="rounded-lg border border-border bg-surface p-3 text-text-muted"
        >
          Video URL blocked for security reasons.
        </div>
      ) : needsAuthBlobFetch && mediaLoading ? (
        <div
          data-testid="chat-video-loading"
          className="rounded-lg border border-border bg-surface p-3 text-text-muted"
        >
          Loading video preview…
        </div>
      ) : needsAuthBlobFetch && mediaError ? (
        <div
          role="alert"
          data-testid="chat-video-error"
          className="rounded-lg border border-danger/40 bg-danger/10 p-3 text-danger"
        >
          {mediaError}
        </div>
      ) : resolvedVideoSrc ? (
        <video
          controls
          playsInline
          aria-label={generation.prompt || "Generated video preview"}
          src={resolvedVideoSrc}
          className="max-h-72 w-full rounded-lg border border-border bg-surface"
        />
      ) : (
        <div className="rounded-lg border border-border bg-surface p-3 text-text-muted">
          {generation.status === "pending_media"
            ? `Video media pending (${generation.duration_seconds}s · ${generation.aspect_ratio})`
            : `Video preview ready (${generation.duration_seconds}s · ${generation.aspect_ratio})`}
        </div>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-caption text-text-subtle">
          {isDurable
            ? `Durable copy: ${generation.saved_copy_id}`
            : "Preview stays ephemeral until you save a copy."}
        </span>
        {!isDurable && onSaveCopy && (
          <button
            type="button"
            disabled={saving}
            onClick={() => onSaveCopy(generation.generation_id)}
            className="min-h-8 rounded-lg bg-primary px-2.5 py-1 text-control [@media(pointer:coarse)]:min-h-11 font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
          >
            {saving ? "Saving…" : "Save copy"}
          </button>
        )}
      </div>
    </div>
  )
}

export interface LiveVideoControlBarProps {
  session: LiveVideoSessionRecord
  onControl: (
    action: "pause" | "resume" | "mute_video" | "unmute_video" | "stop"
  ) => void
}

export const LiveVideoControlBar: React.FC<LiveVideoControlBarProps> = ({
  session,
  onControl
}) => (
  <div
    data-testid="live-video-control-bar"
    className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-surface2 px-3 py-2 text-xs text-text"
  >
    <div className="flex flex-wrap items-center gap-2">
      <span className="font-medium text-text">
        Live {session.source} ({session.state})
      </span>
      <span className="text-caption text-text-muted">
        Live frames are never saved
      </span>
    </div>
    <div className="flex flex-wrap items-center gap-1.5">
      {session.state === "active" ? (
        <button
          type="button"
          onClick={() => onControl("pause")}
          className={liveVideoActionClass}
        >
          Pause
        </button>
      ) : session.state === "paused" ? (
        <button
          type="button"
          onClick={() => onControl("resume")}
          className={liveVideoActionClass}
        >
          Resume
        </button>
      ) : null}
      {session.state !== "stopped" && (
        <>
          <button
            type="button"
            onClick={() =>
              onControl(session.video_muted ? "unmute_video" : "mute_video")
            }
            className={liveVideoActionClass}
          >
            {session.video_muted ? "Show video" : "Hide video"}
          </button>
          <button
            type="button"
            onClick={() => onControl("stop")}
            className="min-h-8 rounded-lg bg-primary px-2 py-1 text-control [@media(pointer:coarse)]:min-h-11 font-medium text-primary-foreground hover:opacity-90"
          >
            Stop
          </button>
        </>
      )}
    </div>
  </div>
)
