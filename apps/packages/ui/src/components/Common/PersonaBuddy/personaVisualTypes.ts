export type PersonaVisualRenderError =
  | "missing_animation"
  | "missing_asset"
  | "unsupported_region"
  | "asset_load_failed"
  | "static_asset_unsupported"
  | "video_playback_failed"

export type PersonaVisualRenderErrorHandler = (
  error: PersonaVisualRenderError | null
) => void

export type PersonaVisualVideoPresentation = {
  durationMs: number
  elapsedMs: number
}

export const PERSONA_VIDEO_FRAME_TIMEOUT_MS = 4_000
