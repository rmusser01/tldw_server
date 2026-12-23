import React from "react"

import type {
  PersonaVisualAnimation,
  PersonaVisualAsset,
  PersonaVisualFrame,
  PersonaVisualManifest,
  PersonaVisualStateId
} from "@/types/persona-visuals"
import {
  acquirePersonaVisualAsset,
  type PersonaVisualAssetHandle
} from "@/services/persona-visual-assets"

import { PersonaVisualRequestContext } from "./PersonaVisualRequestContext"
import { usePersonaVisualAssetUrls } from "./usePersonaVisualAssetUrls"

import { normalizeFrames, resolveSpriteAnimationForState } from "./personaVisualAssets"
import type {
  PersonaVisualRenderError,
  PersonaVisualRenderErrorHandler
} from "./personaVisualTypes"

export type SpriteFrameRendererProps = {
  manifest: PersonaVisualManifest
  assets: Record<string, PersonaVisualAsset>
  state?: PersonaVisualStateId
  requestedState?: PersonaVisualStateId
  generation?: number
  reducedMotion?: boolean
  fallbackLabel: string
  className?: string
  onRenderError?: PersonaVisualRenderErrorHandler
  animate?: boolean
  fitSize?: number
  onReady?: () => void
  onFailure?: (error: PersonaVisualRenderError) => void
  onComplete?: () => void
}

export const normalizePersonaVisualFrames = normalizeFrames
export const resolveAnimationForState = resolveSpriteAnimationForState

export const resolveInitialFrameIndex = (
  animation: PersonaVisualAnimation,
  frames: PersonaVisualFrame[]
): number => {
  if (
    typeof animation.preview_frame === "number" &&
    Number.isInteger(animation.preview_frame) &&
    animation.preview_frame >= 0 &&
    animation.preview_frame < frames.length
  ) {
    return animation.preview_frame
  }
  if (animation.preview_asset_id) {
    const previewIndex = frames.findIndex(
      (frame) => frame.asset_id === animation.preview_asset_id
    )
    if (previewIndex >= 0) return previewIndex
  }
  return 0
}

const resolveFrameDuration = (
  frame: PersonaVisualFrame,
  animation: PersonaVisualAnimation
): number => {
  if (typeof frame.duration_ms === "number" && frame.duration_ms > 0) {
    return frame.duration_ms
  }
  if (typeof animation.frame_rate === "number" && animation.frame_rate > 0) {
    return Math.max(16, Math.round(1000 / animation.frame_rate))
  }
  return 100
}

const renderFrame = ({
  frame,
  asset,
  assetUrl,
  visualState,
  fallbackLabel,
  className,
  fitSize,
  clipPathId
}: {
  frame: PersonaVisualFrame
  asset: PersonaVisualAsset
  assetUrl: string
  visualState: PersonaVisualStateId
  fallbackLabel: string
  className?: string
  fitSize?: number
  clipPathId: string
}) => {
  const sharedProps = {
    "data-testid": "persona-visual-frame",
    "data-visual-state": visualState,
    className
  }
  if (frame.region) {
    const region = frame.region
    if (fitSize) {
      return (
        <svg
          {...sharedProps}
          role="img"
          aria-label={fallbackLabel}
          width={fitSize}
          height={fitSize}
          viewBox={`${region.x} ${region.y} ${region.width} ${region.height}`}
          preserveAspectRatio="xMidYMid meet"
        >
          <defs>
            <clipPath id={clipPathId}>
              <rect x={region.x} y={region.y} width={region.width} height={region.height} />
            </clipPath>
          </defs>
          <image
            href={assetUrl}
            clipPath={`url(#${clipPathId})`}
            width={asset.width ?? undefined}
            height={asset.height ?? undefined}
          />
        </svg>
      )
    }
    const offsetX = region.x === 0 ? 0 : -region.x
    const offsetY = region.y === 0 ? 0 : -region.y
    return (
      <div
        {...sharedProps}
        role="img"
        aria-label={fallbackLabel}
        style={{
          width: `${region.width}px`,
          height: `${region.height}px`,
          backgroundImage: `url(${assetUrl})`,
          backgroundPosition: `${offsetX}px ${offsetY}px`,
          backgroundSize:
            asset.width && asset.height
              ? `${asset.width}px ${asset.height}px`
              : undefined,
          backgroundRepeat: "no-repeat"
        }}
      />
    )
  }
  return (
    <img
      {...sharedProps}
      alt={fallbackLabel}
      src={assetUrl}
      width={asset.width ?? undefined}
      height={asset.height ?? undefined}
      draggable={false}
    />
  )
}

const isFiniteNumber = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value)

export const hasUnsupportedRegion = (
  frame: PersonaVisualFrame,
  asset: PersonaVisualAsset
): boolean => {
  if (!frame.region) return false
  const { x, y, width, height } = frame.region
  if (
    !isFiniteNumber(x) ||
    !isFiniteNumber(y) ||
    !isFiniteNumber(width) ||
    !isFiniteNumber(height)
  ) {
    return true
  }
  if (x < 0 || y < 0 || width <= 0 || height <= 0) {
    return true
  }
  if (isFiniteNumber(asset.width) && x + width > asset.width) {
    return true
  }
  if (isFiniteNumber(asset.height) && y + height > asset.height) {
    return true
  }
  return false
}

export const SpriteFrameRenderer: React.FC<SpriteFrameRendererProps> = ({
  manifest,
  assets,
  state,
  requestedState,
  generation = 0,
  reducedMotion = false,
  fallbackLabel,
  className,
  onRenderError,
  animate = true,
  fitSize,
  onReady,
  onFailure,
  onComplete
}) => {
  const { requestScope, decodeFrames } = React.useContext(PersonaVisualRequestContext)
  const clipPathId = React.useId()
  const companionMode = requestedState !== undefined
  const visualState = requestedState ?? state ?? "idle"
  const resolved = React.useMemo(
    () => resolveAnimationForState(manifest, visualState),
    [manifest, visualState]
  )
  const frames = React.useMemo(
    () => normalizePersonaVisualFrames(resolved?.animation),
    [resolved]
  )
  const initialFrameIndex = React.useMemo(
    () => (resolved ? resolveInitialFrameIndex(resolved.animation, frames) : 0),
    [frames, resolved]
  )
  const [frameIndex, setFrameIndex] = React.useState(initialFrameIndex)
  const handleRef = React.useRef<PersonaVisualAssetHandle | null>(null)
  const requestRef = React.useRef(0)
  const reportedFailureRef = React.useRef<string | null>(null)
  const generationRef = React.useRef(generation)
  const [presented, setPresented] = React.useState<{
    frame: PersonaVisualFrame
    asset: PersonaVisualAsset
    url: string
    generation: number
  } | null>(null)
  const [loadError, setLoadError] = React.useState<PersonaVisualRenderError | null>(null)

  generationRef.current = generation

  React.useEffect(() => {
    setFrameIndex(initialFrameIndex)
  }, [initialFrameIndex, reducedMotion, resolved?.animationId, visualState])

  const frame = frames[reducedMotion ? initialFrameIndex : frameIndex] ?? frames[0]
  const asset = frame ? assets[frame.asset_id] : null
  const resolveAssetUrl = usePersonaVisualAssetUrls(
    assets, companionMode ? null : asset ?? null, reducedMotion && !companionMode
  )
  const assetUrl = asset ? resolveAssetUrl(asset) : null
  const structuralError: PersonaVisualRenderError | null = !resolved || !frame
    ? "missing_animation"
    : !asset
      ? "missing_asset"
      : hasUnsupportedRegion(frame, asset)
        ? "unsupported_region"
        : reducedMotion && asset.mime_type !== "image/png"
          ? "static_asset_unsupported"
          : null

  React.useEffect(() => {
    if (companionMode || !animate || reducedMotion || !assetUrl || !resolved || frames.length <= 1) {
      return undefined
    }
    const currentFrame = frames[frameIndex] ?? frames[0]
    const timer = window.setTimeout(() => {
      setFrameIndex((current) => (current + 1) % frames.length)
    }, resolveFrameDuration(currentFrame, resolved.animation))
    return () => window.clearTimeout(timer)
  }, [animate, assetUrl, companionMode, frameIndex, frames, reducedMotion, resolved])

  React.useEffect(() => {
    if (!companionMode) {
      requestRef.current += 1
      handleRef.current?.release()
      handleRef.current = null
      setPresented(null)
      return undefined
    }
    if (structuralError || !frame || !asset) {
      requestRef.current += 1
      handleRef.current?.release()
      handleRef.current = null
      setPresented(null)
      setLoadError(structuralError)
      const failureKey = structuralError ? `${generation}:${structuralError}` : null
      if (structuralError && reportedFailureRef.current !== failureKey) {
        reportedFailureRef.current = failureKey
        onFailure?.(structuralError)
      }
      return undefined
    }
    const request = ++requestRef.current
    const controller = new AbortController()
    let acquired: PersonaVisualAssetHandle | null = null
    void acquirePersonaVisualAsset(asset, {
      signal: controller.signal,
      stillPngOnly: reducedMotion && !!requestScope,
      requestScope
    })
      .then(async (handle) => {
        acquired = handle
        if (decodeFrames && !controller.signal.aborted) {
          const image = new Image()
          image.src = handle.url
          await image.decode()
        }
        if (
          controller.signal.aborted
          || request !== requestRef.current
          || generation !== generationRef.current
        ) {
          acquired?.release()
          acquired = null
          return
        }
        const previous = handleRef.current
        handleRef.current = handle
        acquired = null
        setPresented({ frame, asset, url: handle.url, generation })
        setLoadError(null)
        reportedFailureRef.current = null
        previous?.release()
        onReady?.()
      })
      .catch(() => {
        if (controller.signal.aborted || request !== requestRef.current) return
        acquired?.release()
        acquired = null
        setLoadError("asset_load_failed")
        const failureKey = `${generation}:asset_load_failed`
        if (reportedFailureRef.current !== failureKey) {
          reportedFailureRef.current = failureKey
          onFailure?.("asset_load_failed")
        }
      })
    return () => {
      controller.abort()
      acquired?.release()
      acquired = null
    }
  }, [asset, companionMode, decodeFrames, frame, generation, onFailure, onReady, reducedMotion, requestScope, structuralError])

  React.useEffect(() => () => {
    requestRef.current += 1
    handleRef.current?.release()
    handleRef.current = null
  }, [])

  React.useEffect(() => {
    if (
      !companionMode
      || !animate
      || reducedMotion
      || !resolved
      || !frame
      || presented?.generation !== generation
      || presented.frame !== frame
      || (frames.length <= 1 && !onComplete)
    ) return undefined
    const currentFrame = frames[frameIndex] ?? frames[0]
    const timer = window.setTimeout(() => {
      if (generationRef.current !== generation) return
      if (frames.length <= 1) {
        onComplete?.()
        return
      }
      setFrameIndex((current) => {
        const next = (current + 1) % frames.length
        if (next === initialFrameIndex) onComplete?.()
        return next
      })
    }, resolveFrameDuration(currentFrame, resolved.animation))
    return () => window.clearTimeout(timer)
  }, [animate, companionMode, frame, frameIndex, frames, generation, initialFrameIndex, onComplete, presented, reducedMotion, resolved])

  const legacyError: PersonaVisualRenderError | null = structuralError ?? (assetUrl === null ? "missing_asset" : null)
  const error = companionMode ? structuralError ?? loadError : legacyError

  React.useEffect(() => {
    onRenderError?.(error)
  }, [error, onRenderError])

  if (companionMode && (!presented || (reducedMotion && (presented.frame !== frame || presented.asset !== asset)))) {
    return <span>{fallbackLabel}</span>
  }
  if (!companionMode && (error || !frame || !asset || !assetUrl)) {
    return <span>{fallbackLabel}</span>
  }

  return renderFrame({
    frame: companionMode ? presented!.frame : frame!,
    asset: companionMode ? presented!.asset : asset!,
    assetUrl: companionMode ? presented!.url : assetUrl!,
    visualState,
    fallbackLabel,
    className,
    fitSize,
    clipPathId
  })
}

export default SpriteFrameRenderer
