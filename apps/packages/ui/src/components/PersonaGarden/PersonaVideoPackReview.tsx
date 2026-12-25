import React from "react"
import { Button, Checkbox } from "antd"
import { useTranslation } from "react-i18next"

import { UNAVAILABLE_STATE_LABEL } from "@/design-system/states"
import {
  asPersonaVisualStateId,
  isPersonaVisualBuiltinStateId,
  PERSONA_VISUAL_BUILTIN_STATES,
  type PersonaVideoManifest,
  type PersonaVisualPack,
  type PersonaVisualStateId
} from "@/types/persona-visuals"

import { getAssetsById, resolveSpriteAnimationForState } from "../Common/PersonaBuddy/personaVisualAssets"
import { PersonaVisualRendererHost } from "../Common/PersonaBuddy/personaVisualRenderers"
import type { PersonaVisualRenderError } from "../Common/PersonaBuddy/personaVisualTypes"

type PersonaVideoPackReviewProps = {
  pack: PersonaVisualPack
  manifest: PersonaVideoManifest
  sectionRef: React.Ref<HTMLElement>
  confirmation?: {
    checked: boolean
    disabled: boolean
    onChange: (checked: boolean) => void
  }
}

export function PersonaVideoPackReview({ pack, manifest, sectionRef, confirmation }: PersonaVideoPackReviewProps) {
  const { t } = useTranslation("sidepanel")
  const copy = (key: string, defaultValue: string, values?: Record<string, string | number>) =>
    t(`personaGarden.visuals.videoReview.${key}`, { defaultValue, ...values })
  const headingId = React.useId()
  const [state, setState] = React.useState<PersonaVisualStateId>("idle")
  const [raster, setRaster] = React.useState<"loading" | "ready" | "failed">("loading")
  const [playback, setPlayback] = React.useState<"still" | "playing" | "unavailable">("still")
  const assets = React.useMemo(() => getAssetsById(pack), [pack])
  const states = [
    ...PERSONA_VISUAL_BUILTIN_STATES,
    ...Object.keys(manifest.states).filter((stateId) => !isPersonaVisualBuiltinStateId(stateId))
      .map(asPersonaVisualStateId)
  ]
  const mappedFallback = resolveSpriteAnimationForState(manifest.fallback_manifest, state, false)
  const fallback = mappedFallback ?? resolveSpriteAnimationForState(manifest.fallback_manifest, "idle", false)
  const animationId = manifest.states[state]?.animation_id
  const clip = animationId ? manifest.animations[animationId] : undefined
  const asset = clip ? assets[clip.asset_id] : undefined
  const video = asset?.mime_type === "video/webm" ? asset : undefined
  const actions = pack.companion_behavior?.entries.filter((entry) => entry.state === state) ?? []
  const playing = playback === "playing"

  const onReady = React.useCallback(() => setRaster("ready"), [])
  const stopVideo = React.useCallback(() => setPlayback("still"), [])
  const onVideoUnavailable = React.useCallback(() => setPlayback("unavailable"), [])
  const onFailure = React.useCallback((error: PersonaVisualRenderError) => {
    if (error === "video_playback_failed") {
      onVideoUnavailable()
    } else {
      setRaster("failed")
      stopVideo()
    }
  }, [onVideoUnavailable, stopVideo])

  return (
    <section ref={sectionRef} tabIndex={-1} aria-labelledby={headingId}
      className="space-y-3 rounded-lg border border-border bg-surface p-3">
      <h3 id={headingId} className="text-sm font-medium text-text">{copy("heading", "Video and fallback review")}</h3>
      <div className="grid items-start gap-3 sm:grid-cols-2">
        <div className="grid h-44 min-w-0 place-items-center overflow-hidden rounded border border-border bg-bg"
          style={{
            backgroundImage: "conic-gradient(rgb(var(--color-text-muted) / 0.12) 25%, transparent 0 50%, rgb(var(--color-text-muted) / 0.12) 0 75%, transparent 0)",
            backgroundSize: "16px 16px"
          }}>
          <PersonaVisualRendererHost key={state} pack={pack} requestedState={state} generation={0}
            actionToken={playing ? 1 : null} reducedMotion={!playing}
            fallbackLabel={copy("visualPreview", "Visual preview")}
            className="max-h-44 max-w-full object-contain"
            onReady={onReady} onFailure={onFailure} onVideoFallback={onVideoUnavailable} onComplete={stopVideo} />
        </div>
        <div className="min-w-0 space-y-2 text-xs text-text-muted">
          <label className="block">
            <span className="mb-1 block">{copy("statePicker", "State to preview")}</span>
            <select className="w-full rounded border border-border bg-bg px-2 py-1 text-sm text-text" value={state}
              onChange={(event) => {
                setState(asPersonaVisualStateId(event.target.value))
                setRaster("loading")
                stopVideo()
              }}>
              {states.map((stateId) => (
                <option value={stateId} key={stateId}>
                  {isPersonaVisualBuiltinStateId(stateId)
                    ? t(`personaGarden.visuals.videoCreator.states.${stateId}`, {
                        defaultValue: stateId[0].toUpperCase() + stateId.slice(1).replaceAll("_", " ")
                      })
                    : stateId}
                </option>
              ))}
            </select>
          </label>
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1">
            <dt>{copy("rasterAnimation", "Raster animation")}</dt>
            <dd className="break-words text-text">
              {fallback?.animationId ?? copy("missingFallback", UNAVAILABLE_STATE_LABEL)}
              {!mappedFallback && fallback ? (
                <span className="block text-text-muted">{copy("idleFallback", "Uses the idle raster.")}</span>
              ) : null}
            </dd>
            <dt>{copy("videoClip", "Video clip")}</dt>
            <dd className="break-words text-text">{video
              ? video.original_filename || video.id
              : clip ? copy("missingClip", UNAVAILABLE_STATE_LABEL) : copy("noClip", "Raster only")}</dd>
            {animationId ? <>
              <dt>{copy("videoAnimation", "Video animation")}</dt>
              <dd className="break-words text-text">{animationId}</dd>
            </> : null}
            {actions.map((action) => (
              <React.Fragment key={action.trigger}>
                <dt>{copy("actionTrigger", "Action trigger")}</dt>
                <dd className="text-text">{copy(`triggers.${action.trigger}`, action.trigger)}</dd>
                {action.movement ? <>
                  <dt>{copy("motionRange", "Motion range")}</dt>
                  <dd className="text-text">{copy("motionPercent", "{{start}}%–{{end}}%", {
                    start: Math.round(action.movement.motion_start_ratio * 100),
                    end: Math.round(action.movement.motion_end_ratio * 100)
                  })}</dd>
                </> : null}
              </React.Fragment>
            ))}
          </dl>
          {video && clip ? (
            <div className="flex flex-wrap gap-x-2 gap-y-1">
              {video.width && video.height ? <span>{copy("dimensions", "{{width}} × {{height}} px", {
                width: video.width, height: video.height
              })}</span> : null}
              {video.duration_ms != null ? <span>{copy("duration", "{{seconds}} s", {
                seconds: video.duration_ms / 1000
              })}</span> : null}
              <span>{copy("size", "{{bytes}} bytes", { bytes: video.byte_size })}</span>
              <span>{copy("baseline", "{{percent}}% baseline", { percent: Math.round(clip.alignment.baseline * 100) })}</span>
            </div>
          ) : null}
          {video && playback !== "unavailable" ? (
            <Button size="small" disabled={raster !== "ready"} onClick={playing ? stopVideo : () => setPlayback("playing")}>
              {playing ? copy("stop", "Stop video preview") : copy("play", "Play video preview")}
            </Button>
          ) : null}
          {playback === "unavailable" ? (
            <p role="status">{copy("videoUnavailable", "Video preview is unavailable. You can review the raster fallbacks.")}</p>
          ) : raster === "failed" ? (
            <p role="status">{copy("fallbackUnavailable", "The raster fallback could not load.")}</p>
          ) : raster === "loading" ? (
            <p role="status">{copy("fallbackLoading", "Loading raster fallback…")}</p>
          ) : null}
        </div>
      </div>
      {confirmation ? (
        <Checkbox checked={confirmation.checked} disabled={confirmation.disabled || (raster !== "ready" && !confirmation.checked)}
          onChange={(event) => confirmation.onChange(event.target.checked)}>
          {copy("confirmed", "I reviewed the fallback states and available video clips.")}
        </Checkbox>
      ) : null}
    </section>
  )
}
