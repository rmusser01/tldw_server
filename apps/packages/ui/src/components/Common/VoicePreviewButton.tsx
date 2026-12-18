import React, { useCallback, useEffect, useRef, useState } from "react"
import { Button, Tooltip } from "antd"
import { Play, Square, Loader2 } from "lucide-react"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { runTtsCatalogAction, useTtsCatalogRevision } from "@/hooks/useTtsCatalogScope"

const PREVIEW_TEXT = "Hello, this is a preview of the selected voice."

type VoicePreviewButtonProps = {
  model: string
  voice: string
  provider: string
  backend?: string
  allowFallback?: boolean
  responseFormat?: "mp3" | "wav"
  className?: string
  disabledReason?: string | null
}

type PreviewState = "idle" | "loading" | "playing"

export function VoicePreviewButton(props: VoicePreviewButtonProps) {
  const revision = useTtsCatalogRevision()
  return <ScopedVoicePreviewButton
    {...props}
    revision={revision}
    key={JSON.stringify([revision, props.backend, props.model, props.voice, props.responseFormat])}
  />
}

function ScopedVoicePreviewButton({
  model,
  voice,
  provider,
  backend,
  allowFallback,
  responseFormat = "mp3",
  className,
  disabledReason,
  revision
}: VoicePreviewButtonProps & { revision: number }) {
  const [state, setState] = useState<PreviewState>("idle")
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const urlRef = useRef<string | null>(null)
  const pendingRef = useRef<AbortController | null>(null)

  const cleanup = useCallback(() => {
    pendingRef.current?.abort()
    pendingRef.current = null
    if (audioRef.current) {
      audioRef.current.pause()
      audioRef.current = null
    }
    if (urlRef.current) {
      URL.revokeObjectURL(urlRef.current)
      urlRef.current = null
    }
  }, [])

  useEffect(() => {
    return cleanup
  }, [cleanup])

  const handleClick = useCallback(async () => {
    if (state === "playing") {
      cleanup()
      setState("idle")
      return
    }

    if (disabledReason || !voice || provider === "browser" || state === "loading") {
      return
    }

    setState("loading")
    const pending = new AbortController()
    pendingRef.current = pending
    try {
      const result = await runTtsCatalogAction(revision, (signal) => tldwClient.synthesizeSpeechDetailed(PREVIEW_TEXT, {
        model,
        voice,
        responseFormat,
        backend,
        requireExplicitBackend: Boolean(backend),
        allowFallback,
        signal
      }), pending.signal)
      pending.signal.throwIfAborted()

      const blob = new Blob([result.buffer], { type: responseFormat === "wav" ? "audio/wav" : "audio/mpeg" })
      const url = URL.createObjectURL(blob)
      urlRef.current = url

      const audio = new Audio(url)
      audioRef.current = audio

      audio.onended = () => {
        cleanup()
        setState("idle")
      }

      await audio.play()
      pending.signal.throwIfAborted()
      setState("playing")
    } catch {
      if (pending.signal.aborted) return
      cleanup()
      setState("idle")
    }
  }, [state, model, voice, provider, backend, allowFallback, responseFormat, revision, disabledReason, cleanup])

  const disabled =
    state !== "playing" &&
    (state === "loading" || !voice || provider === "browser" || Boolean(disabledReason))

  const icon =
    state === "loading" ? (
      <Loader2 className="h-3.5 w-3.5 animate-spin" />
    ) : state === "playing" ? (
      <Square className="h-3.5 w-3.5" />
    ) : (
      <Play className="h-3.5 w-3.5" />
    )

  const label = state === "playing" ? "Stop" : "Preview"

  return (
    <Tooltip title={disabledReason || "Preview voice"}>
      <Button
        size="small"
        type="text"
        disabled={disabled}
        onClick={handleClick}
        aria-label="Preview voice"
        className={className}
        icon={icon}
      >
        {label}
      </Button>
    </Tooltip>
  )
}
