import React from "react"

import {
  acquirePersonaVisualAsset,
  PERSONA_VIDEO_MAX_BYTES,
  type PersonaVisualAssetHandle
} from "@/services/persona-visual-assets"
import type { PersonaVideoAnimation, PersonaVisualAsset } from "@/types/persona-visuals"

import { PersonaVisualRequestContext } from "./PersonaVisualRequestContext"
import { SpriteFrameRenderer } from "./SpriteFrameRenderer"
import { getAssetsById, resolveSpriteAnimationForState, videoManifestFor } from "./personaVisualAssets"
import type { PersonaVisualRendererComponentProps } from "./personaVisualRenderers"
import type { PersonaVisualVideoPresentation } from "./personaVisualTypes"
import { probePersonaVideoAlpha, waitForPersonaVideoFrame } from "./personaVideoPlayback"

export { videoManifestFor }

type Clip = {
  key: string
  mediaKey: string
  packKey: string
  actionToken: number | null
  asset: PersonaVisualAsset
  animation: PersonaVideoAnimation
}

const failureKey = (clip: Clip) => clip.actionToken === null ? clip.mediaKey : clip.key
const corruptKey = (clip: Clip) => `${clip.packKey}:${clip.asset.id}`

const waitForClipEnd = (video: HTMLVideoElement, signal: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const events = new AbortController()
    const stopped = () => finish()
    const finish = (error?: Error) => {
      events.abort()
      signal.removeEventListener("abort", stopped)
      if (error) reject(error)
      else resolve()
    }
    if (signal.aborted || video.ended) {
      resolve()
      return
    }
    signal.addEventListener("abort", stopped, { once: true })
    video.addEventListener("ended", () => finish(), { signal: events.signal })
    video.addEventListener("error", () => finish(new Error("video_decode_failed")), { signal: events.signal })
    video.addEventListener("stalled", () => finish(new Error("video_stall")), { signal: events.signal })
  })

const VideoLayer = ({
  clip,
  visible,
  className,
  label,
  onPresented,
  onRetry,
  onFailure,
  onEnd
}: {
  clip: Clip
  visible: boolean
  className?: string
  label: string
  onPresented: (painted: boolean, presentation?: PersonaVisualVideoPresentation) => void
  onRetry: () => void
  onFailure: (corrupt: boolean) => void
  onEnd: () => void
}) => {
  const { requestScope } = React.useContext(PersonaVisualRequestContext)
  const element = React.useRef<HTMLVideoElement>(null)
  const callbacks = React.useRef({ onPresented, onRetry, onFailure, onEnd })
  callbacks.current = { onPresented, onRetry, onFailure, onEnd }
  React.useEffect(() => {
    const video = element.current
    if (!video) return
    const controller = new AbortController()
    const { signal } = controller
    let handle: PersonaVisualAssetHandle | undefined

    const present = async () => {
      if (!(await probePersonaVideoAlpha().catch(() => false)) || signal.aborted) {
        if (!signal.aborted) callbacks.current.onFailure(false)
        return
      }
      try {
        const acquired = await acquirePersonaVisualAsset(clip.asset, {
          signal,
          requestScope,
          maxBytes: PERSONA_VIDEO_MAX_BYTES
        })
        if (signal.aborted) {
          acquired.release()
          return
        }
        handle = acquired
      } catch {
        if (!signal.aborted) callbacks.current.onFailure(false)
        return
      }
      let started = false
      let resumeAt = 0
      for (let attempt = 0; attempt < 2 && !signal.aborted; attempt++) {
        const frame = new AbortController()
        const abortFrame = () => frame.abort()
        signal.addEventListener("abort", abortFrame, { once: true })
        try {
          video.src = handle.url
          if (resumeAt > 0) video.currentTime = resumeAt
          await Promise.all([waitForPersonaVideoFrame(video, frame.signal), video.play()])
          if (signal.aborted) return
          callbacks.current.onPresented(true, {
            durationMs: video.duration * 1000,
            elapsedMs: video.currentTime * 1000
          })
          started = true
          await waitForClipEnd(video, signal)
          if (!signal.aborted) callbacks.current.onEnd()
          return
        } catch (error) {
          if (signal.aborted) return
          callbacks.current.onPresented(false)
          const corrupt = error instanceof Error && error.message === "video_decode_failed"
          if (corrupt || attempt === 1) {
            callbacks.current.onFailure(corrupt)
            return
          }
          if (started) callbacks.current.onRetry()
          resumeAt = Number.isFinite(video.currentTime) ? video.currentTime : 0
          video.pause()
          video.removeAttribute("src")
          video.load()
        } finally {
          frame.abort()
          signal.removeEventListener("abort", abortFrame)
        }
      }
    }
    void present()
    return () => {
      controller.abort()
      video.pause()
      video.removeAttribute("src")
      video.load()
      handle?.release()
    }
  }, [clip, requestScope])

  return <video
    ref={element}
    data-testid="persona-buddy-video"
    className={className}
    role="img"
    aria-label={label}
    aria-hidden={!visible}
    muted
    playsInline
    loop={clip.animation.loop && clip.actionToken === null}
    preload="auto"
    style={{
      position: "absolute",
      inset: 0,
      margin: "auto",
      width: "100%",
      height: "100%",
      objectFit: "contain",
      objectPosition: `center ${100 * clip.animation.alignment.baseline}%`,
      visibility: visible ? "visible" : "hidden",
      pointerEvents: "none"
    }}
  />
}

/** Keep the protected sprite fallback underneath each bounded, verified clip. */
export const VideoClipRenderer = (props: PersonaVisualRendererComponentProps) => {
  const { pack, requestedState, generation, actionToken = null, reducedMotion, fallbackLabel, className } = props
  const manifest = videoManifestFor(pack)
  const assets = React.useMemo(() => getAssetsById(pack), [pack])
  const packKey = [pack.persona_id, pack.id, pack.version].join(":")
  const transition = [packKey, generation, actionToken, requestedState].join(":")
  const [ready, setReady] = React.useState("")
  const [painted, setPainted] = React.useState<{ clip: Clip; visible: boolean } | null>(null)
  const [failed, setFailed] = React.useState<string | null>(null)
  const [rasterAction, setRasterAction] = React.useState<string | null>(null)
  const [recovery, recover] = React.useReducer((count: number) => count + 1, 0)
  const corruptAssets = React.useRef(new Set<string>())
  const onReady = props.onReady
  const onFallbackReady = React.useCallback(() => {
    setReady(transition)
    onReady?.()
  }, [onReady, transition])

  React.useEffect(() => {
    if (!failed) return
    const retry = () => {
      setFailed(null)
      recover()
    }
    window.addEventListener("online", retry)
    window.addEventListener("tldw:config-updated", retry)
    return () => {
      window.removeEventListener("online", retry)
      window.removeEventListener("tldw:config-updated", retry)
    }
  }, [failed])
  React.useEffect(() => {
    corruptAssets.current.clear()
    setPainted(null)
  }, [packKey])
  React.useEffect(() => {
    if (reducedMotion) setPainted(null)
  }, [reducedMotion])

  const animationId = manifest?.states[requestedState]?.animation_id
  const animation = animationId ? manifest?.animations[animationId] : undefined
  const asset = animation ? assets[animation.asset_id] : undefined
  const desired = React.useMemo<Clip | null>(() => {
    if (!animation || asset?.mime_type !== "video/webm") return null
    const media = [asset.id, asset.checksum_sha256, recovery].join(":")
    return {
      key: [transition, media].join(":"),
      mediaKey: [packKey, requestedState, media].join(":"),
      packKey,
      actionToken,
      asset,
      animation
    }
  }, [actionToken, animation, asset, packKey, recovery, requestedState, transition])
  const currentFallback = ready === transition
  const previous = painted?.clip
  const retained = desired?.actionToken === null && previous?.actionToken === null &&
    desired.mediaKey === previous.mediaKey ? previous : null
  const candidate = retained ?? desired
  const allowed = candidate && failureKey(candidate) !== failed && !corruptAssets.current.has(corruptKey(candidate))
  const { rasterFallback, onVideoFallback, onFailure, onRenderError } = props
  const rasterSelected = rasterFallback || rasterAction === transition
  const failedVideoAction = !reducedMotion && actionToken !== null && desired !== null && !allowed
  const hasRasterAction = Boolean((failedVideoAction || rasterSelected) && manifest &&
    resolveSpriteAnimationForState(manifest.fallback_manifest, requestedState, false))
  React.useEffect(() => {
    if (rasterAction === transition || (!failedVideoAction && !rasterFallback)) return
    setRasterAction(transition)
    if (hasRasterAction) {
      if (!rasterFallback) onVideoFallback?.()
      onRenderError?.("video_playback_failed")
    } else {
      onFailure?.("video_playback_failed")
    }
  }, [failedVideoAction, hasRasterAction, onFailure, onRenderError, onVideoFallback, rasterAction, rasterFallback, transition])
  const ownedLayer = !reducedMotion && !rasterSelected && allowed && (currentFallback || retained) ? candidate : null
  const ownedKey = ownedLayer?.key
  const ownedKeyRef = React.useRef<string>()
  React.useLayoutEffect(() => {
    ownedKeyRef.current = ownedKey
    return () => { ownedKeyRef.current = undefined }
  }, [ownedKey])
  const layer = reducedMotion || rasterSelected ? null : ownedLayer ??
    (!currentFallback && previous?.packKey === packKey ? previous : null)
  const videoVisible = Boolean(painted?.visible && layer?.key === previous?.key)

  if (!manifest) return <span>{fallbackLabel}</span>
  return <span style={{ display: "inline-grid", position: "relative", placeItems: "center", width: "100%", height: "100%" }}>
    <span style={{ display: "inline-grid", placeItems: "center", visibility: videoVisible ? "hidden" : "visible" }}>
      <SpriteFrameRenderer
        manifest={manifest.fallback_manifest}
        assets={assets}
        requestedState={requestedState}
        generation={generation}
        reducedMotion={reducedMotion}
        fallbackLabel={fallbackLabel}
        className={className}
        onRenderError={props.onRenderError}
        onReady={onFallbackReady}
        onFailure={props.onFailure}
        onComplete={!desired || reducedMotion || (rasterSelected && hasRasterAction) ? props.onComplete : undefined}
      />
    </span>
    {layer && <VideoLayer
      key={layer.key}
      clip={layer}
      visible={videoVisible}
      className={className}
      label={fallbackLabel}
      onPresented={(isPainted, presentation) => {
        if (ownedKeyRef.current !== layer.key) return
        if (isPainted) setPainted({ clip: layer, visible: true })
        else setPainted((current) =>
          current?.clip.key === layer.key ? { clip: layer, visible: false } : current)
        if (presentation) props.onVideoPresented?.(presentation)
      }}
      onRetry={() => {
        if (ownedKeyRef.current === layer.key) props.onVideoRetry?.()
      }}
      onEnd={() => {
        if (ownedKeyRef.current === layer.key) props.onComplete?.()
      }}
      onFailure={(corrupt) => {
        if (ownedKeyRef.current !== layer.key) return
        if (corrupt) corruptAssets.current.add(corruptKey(layer))
        setPainted(null)
        setFailed(failureKey(layer))
        if (layer.actionToken === null) onFailure?.("video_playback_failed")
      }}
    />}
  </span>
}
