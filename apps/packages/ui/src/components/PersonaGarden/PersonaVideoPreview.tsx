import React from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"

import { fetchPersonaVideoPreviewAsset, type PersonaVideoPreviewAsset } from "@/services/persona-video-conversions"

import { probePersonaVideoAlpha } from "../Common/PersonaBuddy/personaVideoPlayback"

type PreviewProps = {
  personaId: string
  jobId: number
  baseline?: number
  onStillsReady: (jobId: number | null) => void
}

type PreviewAsset = { url: string } | { unavailable: true }

function usePreviewAsset(
  personaId: string,
  jobId: number,
  name: PersonaVideoPreviewAsset,
  enabled = true
) {
  const [asset, setAsset] = React.useState<PreviewAsset | null>(null)

  React.useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    let url: string | undefined
    void fetchPersonaVideoPreviewAsset(personaId, jobId, name, controller.signal).then(
      (blob) => {
        if (controller.signal.aborted) return
        url = URL.createObjectURL(blob)
        setAsset({ url })
      }
    ).catch(() => {
      if (!controller.signal.aborted) setAsset({ unavailable: true })
    })
    return () => {
      controller.abort()
      if (url) URL.revokeObjectURL(url)
    }
  }, [enabled, jobId, name, personaId])

  return asset
}

const previewFrameClass = "grid aspect-square place-items-center overflow-hidden rounded border border-border bg-bg sm:aspect-video"

function PreviewContent({ personaId, jobId, baseline = 0.92, onStillsReady, onRetry }: PreviewProps & { onRetry: () => void }) {
  const { t } = useTranslation("sidepanel")
  const before = usePreviewAsset(personaId, jobId, "before")
  const after = usePreviewAsset(personaId, jobId, "after")
  const [beforeLoaded, setBeforeLoaded] = React.useState(false)
  const [afterLoaded, setAfterLoaded] = React.useState(false)
  const [imageError, setImageError] = React.useState(false)
  const [showMotion, setShowMotion] = React.useState(false)
  const [alphaSupported, setAlphaSupported] = React.useState<boolean | null>(null)
  const [motionError, setMotionError] = React.useState(false)
  const clip = usePreviewAsset(personaId, jobId, "clip", showMotion && alphaSupported === true)
  const imagesFailed = Boolean(imageError || before && "unavailable" in before || after && "unavailable" in after)

  React.useEffect(() => {
    if (beforeLoaded && afterLoaded && !imagesFailed) onStillsReady(jobId)
  }, [afterLoaded, beforeLoaded, imagesFailed, jobId, onStillsReady])

  React.useEffect(() => {
    if (!showMotion) return
    let current = true
    void probePersonaVideoAlpha().then(
      (supported) => { if (current) setAlphaSupported(supported) },
      () => { if (current) setAlphaSupported(false) }
    )
    return () => { current = false }
  }, [showMotion])

  const failImage = () => {
    onStillsReady(null)
    setImageError(true)
  }
  const beforeLabel = t("personaGarden.visuals.videoCreator.previewBefore", {
    defaultValue: "Before background removal"
  })
  const afterLabel = t("personaGarden.visuals.videoCreator.previewAfter", {
    defaultValue: "After background removal"
  })
  const stills = [
    { label: beforeLabel, asset: before, loaded: () => setBeforeLoaded(true) },
    { label: afterLabel, asset: after, loaded: () => setAfterLoaded(true) }
  ]

  return (
    <div className="space-y-2">
      <div className="grid grid-cols-2 gap-x-2 gap-y-1">
        {stills.map(({ label, asset, loaded }) => (
          <figure key={label} className="row-span-2 grid min-w-0 grid-rows-subgrid">
            <figcaption className="text-xs font-medium text-text">{label}</figcaption>
            <div className={previewFrameClass}>
              {asset && "url" in asset ? (
                <img src={asset.url} alt={label} onLoad={loaded} onError={failImage}
                  style={label === afterLabel ? { objectPosition: `center ${baseline * 100}%` } : undefined}
                  className="h-full w-full object-contain" />
              ) : null}
            </div>
          </figure>
        ))}
      </div>
      {imagesFailed ? (
        <div className="flex flex-wrap items-center gap-2 text-xs text-text-muted">
          <span role="status">{t("personaGarden.visuals.videoCreator.stillsUnavailable", {
            defaultValue: "The preview stills could not load."
          })}</span>
          <Button size="small" onClick={onRetry}>
            {t("personaGarden.visuals.videoCreator.retryStills", { defaultValue: "Retry stills" })}
          </Button>
        </div>
      ) : !beforeLoaded || !afterLoaded ? (
        <p role="status" className="text-xs text-text-muted">{t("personaGarden.visuals.videoCreator.loadingStills", {
          defaultValue: "Loading preview stills…"
        })}</p>
      ) : null}
      {afterLoaded && !showMotion ? (
        <Button size="small" onClick={() => setShowMotion(true)}>
          {t("personaGarden.visuals.videoCreator.playMotion", { defaultValue: "Play motion preview" })}
        </Button>
      ) : null}
      {alphaSupported === false || motionError || clip && "unavailable" in clip ? (
        <p role="status" className="text-xs text-text-muted">{t("personaGarden.visuals.videoCreator.motionUnavailable", {
          defaultValue: "This browser cannot show transparent motion. Use the stills to review the result."
        })}</p>
      ) : clip && "url" in clip ? (
        <video className="block max-h-64 w-full rounded border border-border bg-bg" src={clip.url}
          style={{ objectFit: "contain", objectPosition: `center ${baseline * 100}%` }}
          aria-label={t("personaGarden.visuals.videoCreator.motionLabel", { defaultValue: "Transparent motion preview" })}
          autoPlay muted playsInline controls onError={() => setMotionError(true)} />
      ) : showMotion ? (
        <p role="status" className="text-xs text-text-muted">{t("personaGarden.visuals.videoCreator.loadingMotion", {
          defaultValue: "Loading motion preview…"
        })}</p>
      ) : null}
    </div>
  )
}

export function PersonaVideoPreview(props: PreviewProps) {
  const [attempt, retry] = React.useReducer((count: number) => count + 1, 0)
  return (
    <PreviewContent {...props}
      key={JSON.stringify([props.personaId, props.jobId, attempt])}
      onRetry={() => {
        props.onStillsReady(null)
        retry()
      }} />
  )
}
