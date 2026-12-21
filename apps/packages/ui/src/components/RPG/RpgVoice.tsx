import { useGeneration, useCampaignModel } from "./generation"
import { useCallback, useEffect, useRef, useState } from "react"
import { Mic } from "lucide-react"
import { useAudioRecorder } from "@/hooks/useAudioRecorder"
import {
  loadServicePromptSnapshot,
  type ServicePromptSnapshot
} from "@/services/service-prompts"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { field } from "./workspace-data"

type Props = {
  reply?: string
  insert?: (text: string) => void
}

const button =
  "rounded-lg border border-border px-3 py-2 font-medium disabled:opacity-50"

/** Keep a single account scope from before microphone access through review. */
export function RpgVoice(props: Props) {
  const [open, setOpen] = useState(false)
  const [scope, setScope] = useState<ServicePromptSnapshot>()
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    const { signal } = controller
    let active: ServicePromptSnapshot | undefined
    function invalidate() {
      setScope(undefined)
      setFailed(true)
    }
    loadServicePromptSnapshot([], { signal })
      .then((snapshot) => {
        if (signal.aborted || snapshot.scopeSignal.aborted) {
          snapshot.release()
          if (!signal.aborted) invalidate()
          return
        }
        active = snapshot
        snapshot.scopeSignal.addEventListener("abort", invalidate)
        setScope(snapshot)
      })
      .catch(() => {
        if (!signal.aborted) invalidate()
      })
    return () => {
      active?.scopeSignal.removeEventListener("abort", invalidate)
      controller.abort()
      active?.release()
    }
  }, [open])

  return (
    <div className="space-y-2 text-sm">
      <button
        type="button"
        aria-expanded={open}
        className="inline-flex items-center gap-2 font-medium text-primary"
        onClick={() => {
          setScope(undefined)
          setFailed(false)
          setOpen(!open)
        }}
      >
        <Mic size={16} aria-hidden />
        Voice
      </button>
      {open &&
        (failed ? (
          <p role="alert">
            Voice unavailable. Check your connection and reopen Voice, or keep
            typing.
          </p>
        ) : scope ? (
          <VoiceControls {...props} scope={scope} />
        ) : (
          <p role="status">Connecting…</p>
        ))}
    </div>
  )
}

function VoiceControls({
  reply,
  insert,
  scope
}: Props & { scope: ServicePromptSnapshot }) {
  const recorder = useAudioRecorder()
  const { reserve } = useGeneration()
  const [model, setModel] = useCampaignModel("transcription_model")
  const [voice, setVoice] = useState("")
  const [speechModel, setSpeechModel] = useCampaignModel("speech_model")
  const [transcript, setTranscript] = useState<string>()
  const [busy, setBusy] = useState<"transcribing" | { reply: string }>()
  const [error, setError] = useState("")
  const hold = useRef<number | string | null>(null)
  const controller = useRef<AbortController>()
  const audio = useRef<HTMLAudioElement>()
  const recording = recorder.status === "recording"
  const capturing = recorder.starting || recording
  const { blob, clearRecording } = recorder

  const stop = useCallback(() => {
    hold.current = null
    controller.current?.abort()
    controller.current = undefined
    if (audio.current) {
      audio.current.onended = audio.current.onerror = null
      audio.current.pause()
      URL.revokeObjectURL(audio.current.src)
      audio.current = undefined
    }
    setBusy(undefined)
    clearRecording()
  }, [clearRecording])

  useEffect(() => {
    if (typeof busy === "object" && busy.reply !== reply) stop()
  }, [busy, reply, stop])

  useEffect(() => {
    const cancelHold = () => {
      if (hold.current !== null) stop()
    }
    window.addEventListener("blur", cancelHold)
    document.addEventListener("visibilitychange", cancelHold)
    return () => {
      window.removeEventListener("blur", cancelHold)
      document.removeEventListener("visibilitychange", cancelHold)
      stop()
    }
  }, [stop])

  function start(source: number | string) {
    // The recorder still owns the last take until its final chunk arrives.
    if (
      hold.current !== null ||
      capturing ||
      busy ||
      blob ||
      scope.scopeSignal.aborted
    )
      return
    hold.current = source
    setError("")
    const capture = new AbortController()
    controller.current = capture
    void recorder
      .startRecording({
        owner: "push_to_talk",
        signal: capture.signal,
        maxDurationMs: 120000
      })
      .catch(() => {
        if (capture.signal.aborted) return
        stop()
        setError(
          "Could not start recording. Check microphone permission and close other recordings."
        )
      })
  }

  function release(source: number | string) {
    if (hold.current !== source) return
    hold.current = null
    // A quick release can arrive before the permission state has rendered.
    if (recording) recorder.stopRecording()
    else if (!blob) controller.current?.abort()
  }

  async function transcribe() {
    if (!blob || !controller.current || busy || scope.scopeSignal.aborted)
      return
    const { signal } = controller.current
    setBusy("transcribing")
    setError("")
    clearRecording()
    try {
      if (reserve)
        await reserve("voice", model.trim() || "Default transcription", signal)
      if (signal.aborted || scope.scopeSignal.aborted) return
      const result = await tldwClient.transcribeAudio(blob, {
        model: model.trim() || undefined,
        ephemeral: true,
        requestScope: scope.requestScope,
        signal
      })
      if (signal.aborted || scope.scopeSignal.aborted) return
      const text = typeof result === "string" ? result : result?.text
      if (typeof text === "string" && text.trim()) setTranscript(text.trim())
      else setError("No speech recognized. Record again or type your action.")
    } catch {
      if (!signal.aborted)
        setError("Transcription failed. Check the model or type your action.")
    } finally {
      if (!signal.aborted) stop()
    }
  }

  async function play() {
    if (!reply || busy || scope.scopeSignal.aborted) return
    setBusy({ reply })
    setError("")
    const request = new AbortController()
    controller.current = request
    function failed() {
      if (request.signal.aborted) return
      stop()
      setError("Could not play the reply. Check the speech model and voice.")
    }
    try {
      if (reserve) await reserve("voice", speechModel.trim(), request.signal)
      if (request.signal.aborted || scope.scopeSignal.aborted) return
      const buffer = await tldwClient.synthesizeSpeech(reply, {
        requestScope: scope.requestScope,
        signal: request.signal,
        model: speechModel.trim(),
        voice: voice || undefined,
        responseFormat: "wav",
        stream: false
      })
      if (request.signal.aborted || scope.scopeSignal.aborted) return
      const player = new Audio()
      audio.current = player
      player.src = URL.createObjectURL(
        new Blob([buffer], { type: "audio/wav" })
      )
      player.onended = stop
      player.onerror = failed
      await player.play()
    } catch {
      failed()
    }
  }

  const issue =
    error ||
    (recorder.error && "Recording failed. Check your microphone and try again.")
  return (
    <div
      className="space-y-3 rounded-lg bg-surface2 p-3"
      onKeyDown={(event) => {
        if (event.key === "Escape") stop()
        if (event.key === "Enter" && event.target instanceof HTMLInputElement)
          event.preventDefault()
      }}
    >
      {insert &&
        (transcript !== undefined ? (
          <>
            <label className="block">
              Transcript
              <textarea
                className={field}
                value={transcript}
                onChange={(event) => setTranscript(event.target.value)}
              />
            </label>
            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                className={button}
                disabled={!transcript.trim()}
                onClick={() => {
                  insert(transcript.trim())
                  setTranscript(undefined)
                }}
              >
                Insert into action
              </button>
              <button type="button" onClick={() => setTranscript(undefined)}>
                Discard transcript
              </button>
            </div>
          </>
        ) : busy === "transcribing" ? (
          <button type="button" className={button} onClick={stop}>
            Cancel transcription
          </button>
        ) : blob ? (
          <>
            <p className="text-xs">
              {blob.size
                ? "Transcribing sends this clip to your server without saving it there. Your speech provider’s data policy applies."
                : "No audio captured. Discard and try again."}
            </p>
            <label className="block">
              Transcription model
              <input
                className={field}
                placeholder="Server default"
                value={model}
                onChange={(event) => setModel(event.target.value)}
              />
            </label>
            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                className={button}
                disabled={!blob.size}
                onClick={transcribe}
              >
                Transcribe recording
              </button>
              <button type="button" onClick={stop}>
                Discard recording
              </button>
            </div>
          </>
        ) : (
          <>
            <p className="text-xs">
              Hold the button or press and hold Space or Enter. Release to stop.
              Review before uploading.
            </p>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                className={button + " touch-none select-none"}
                disabled={!!busy}
                onPointerDown={(event) => {
                  if (event.button !== 0) return
                  event.currentTarget.setPointerCapture?.(event.pointerId)
                  start(event.pointerId)
                }}
                onPointerUp={(event) => release(event.pointerId)}
                onPointerCancel={(event) => {
                  if (hold.current === event.pointerId) stop()
                }}
                onLostPointerCapture={(event) => {
                  if (hold.current === event.pointerId) stop()
                }}
                onContextMenu={(event) => event.preventDefault()}
                onKeyDown={(event) => {
                  if (event.key === " " || event.key === "Enter") {
                    event.preventDefault()
                    if (!event.repeat) start(event.key)
                  }
                }}
                onKeyUp={(event) => release(event.key)}
                onBlur={() => {
                  if (hold.current !== null) stop()
                }}
              >
                Hold to talk
              </button>
              {capturing && (
                <>
                  <span role="status">
                    {recording
                      ? "Recording…"
                      : "Waiting for microphone permission…"}
                  </span>
                  <button type="button" onClick={stop}>
                    Cancel recording
                  </button>
                </>
              )}
            </div>
          </>
        ))}
      {reply && !capturing && !blob && busy !== "transcribing" && (
        <div className="flex flex-wrap items-end gap-3">
          <label className="min-w-0 flex-1">
            Speech model
            <input
              className={field}
              value={speechModel}
              disabled={!!busy}
              onChange={(event) => setSpeechModel(event.target.value)}
            />
          </label>
          <label>
            NPC voice
            <select
              className={field}
              value={voice}
              disabled={!!busy}
              onChange={(event) => setVoice(event.target.value)}
            >
              <option value="">Default</option>
              <option value="af_heart">Heart</option>
              <option value="am_michael">Michael</option>
            </select>
          </label>
          {typeof busy === "object" ? (
            <button type="button" className={button} onClick={stop}>
              Stop playback
            </button>
          ) : (
            <button
              type="button"
              className={button}
              disabled={!speechModel.trim()}
              onClick={play}
            >
              Play latest reply
            </button>
          )}
        </div>
      )}
      {issue && (
        <p role="alert" className="text-destructive">
          {issue}
        </p>
      )}
    </div>
  )
}
