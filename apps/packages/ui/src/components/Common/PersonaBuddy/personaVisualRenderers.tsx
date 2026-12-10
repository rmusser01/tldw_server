import React from "react"

import type {
  PersonaVisualPack,
  PersonaVisualRendererType,
  PersonaVisualStateId
} from "@/types/persona-visuals"

import { getAssetsById, normalizeFrames } from "./personaVisualAssets"
import { SpriteFrameRenderer } from "./SpriteFrameRenderer"
import { VideoClipRenderer, videoManifestFor } from "./VideoClipRenderer"
import type {
  PersonaVisualRenderError,
  PersonaVisualRenderErrorHandler,
  PersonaVisualVideoPresentation
} from "./personaVisualTypes"

export type PersonaVisualRendererComponentProps = {
  pack: PersonaVisualPack
  requestedState: PersonaVisualStateId
  generation: number
  actionToken?: number | null
  rasterFallback?: boolean
  reducedMotion: boolean
  fallbackLabel: string
  className?: string
  onRenderError?: PersonaVisualRenderErrorHandler
  onReady?: () => void
  onVideoPresented?: (presentation: PersonaVisualVideoPresentation) => void
  onVideoRetry?: () => void
  onVideoFallback?: () => void
  onFailure?: (error: PersonaVisualRenderError) => void
  onComplete?: () => void
}

export type PersonaVisualRendererRegistration = {
  rendererType: PersonaVisualRendererType
  canRender: (pack: PersonaVisualPack | null | undefined) => boolean
  Component: React.ComponentType<PersonaVisualRendererComponentProps>
}

const SpriteFrameRendererHost: React.FC<PersonaVisualRendererComponentProps> = ({
  pack,
  requestedState,
  generation,
  reducedMotion,
  fallbackLabel,
  className,
  onRenderError,
  onReady,
  onFailure,
  onComplete
}) => (
  <SpriteFrameRenderer
    manifest={pack.manifest}
    assets={getAssetsById(pack)}
    requestedState={requestedState}
    generation={generation}
    reducedMotion={reducedMotion}
    fallbackLabel={fallbackLabel}
    className={className}
    onRenderError={onRenderError}
    onReady={onReady}
    onFailure={onFailure}
    onComplete={onComplete}
  />
)

const SPRITE_FRAME_REGISTRATION: PersonaVisualRendererRegistration = {
  rendererType: "sprite_frames",
  canRender: (pack) => {
    if (pack?.renderer_type !== "sprite_frames" || !pack.manifest) {
      return false
    }
    const assetsById = getAssetsById(pack)
    return Object.values(pack.manifest.animations || {}).some((animation) =>
      normalizeFrames(animation).some((frame) => Boolean(assetsById[frame.asset_id]))
    )
  },
  Component: SpriteFrameRendererHost
}

const RENDERERS: Partial<
  Record<PersonaVisualRendererType, PersonaVisualRendererRegistration>
> = {
  sprite_frames: SPRITE_FRAME_REGISTRATION,
  video_clips: {
    rendererType: "video_clips",
    canRender: (pack) => !!videoManifestFor(pack),
    Component: VideoClipRenderer
  }
}

const isRegisteredRendererType = (
  rendererType: string
): rendererType is PersonaVisualRendererType =>
  Object.prototype.hasOwnProperty.call(RENDERERS, rendererType)

export const getPersonaVisualRenderer = (
  rendererType: PersonaVisualRendererType | string | null | undefined
): PersonaVisualRendererRegistration | null => {
  if (!rendererType) return null
  const rendererKey = String(rendererType)
  return isRegisteredRendererType(rendererKey) ? RENDERERS[rendererKey] ?? null : null
}

export const canRenderPersonaVisualPack = (
  pack: PersonaVisualPack | null | undefined
): boolean => Boolean(pack && getPersonaVisualRenderer(pack.renderer_type)?.canRender(pack))

export const PersonaVisualRendererHost: React.FC<
  PersonaVisualRendererComponentProps
> = (props) => {
  const renderer = getPersonaVisualRenderer(props.pack.renderer_type)
  if (!renderer || !props.pack.manifest) {
    return <span>{props.fallbackLabel}</span>
  }
  const Component = renderer.Component
  return <Component {...props} />
}
