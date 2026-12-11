import { useCallback, useEffect, useRef, useState } from "react"
import {
  createAudioCaptureBusyError,
  getGlobalAudioCaptureSessionCoordinator,
  type AudioCaptureOwner
} from "@/audio"

export type AudioRecorderStatus = "idle" | "recording"

export type AudioRecorderOptions = {
  deviceId?: string | null
  owner?: AudioCaptureOwner
  maxDurationMs?: number
  maxDurationOverrunMs?: number
  maxBytes?: number
  signal?: AbortSignal
}

function buildAudioConstraints(
  deviceId?: string | null
): MediaStreamConstraints["audio"] {
  return deviceId ? { deviceId: { exact: deviceId } } : true
}

export interface AudioRecorderResult {
  status: AudioRecorderStatus
  starting: boolean
  blob: Blob | null
  durationMs: number
  error: string | null
  startRecording: (options?: AudioRecorderOptions) => Promise<void>
  stopRecording: () => void
  clearRecording: () => void
  loadBlob: (blob: Blob, durationMs: number) => boolean
}

type CaptureAttempt = {
  stop: () => void
  dispose: () => void
}

const TIMER_INTERVAL_MS = 200
const TIMER_DELAY_MAX_MS = 2 ** 31 - 1
const STOP_MARGIN_MS = 20
const DURATION_LIMIT_ERROR = "This take exceeded the recording duration limit."
const SIZE_LIMIT_ERROR = "This take exceeded the recording size limit."
const RECORDING_ERROR = "Microphone recording failed. Check your microphone and try again."

export function useAudioRecorder(): AudioRecorderResult {
  const [status, setStatus] = useState<AudioRecorderStatus>("idle")
  const [starting, setStarting] = useState(false)
  const [blob, setBlob] = useState<Blob | null>(null)
  const [durationMs, setDurationMs] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const mountedRef = useRef(false)
  const attemptRef = useRef<CaptureAttempt | null>(null)
  const detachResultSignalRef = useRef<(() => void) | null>(null)

  const clearRecording = useCallback(() => {
    detachResultSignalRef.current?.()
    setBlob(null)
    setDurationMs(0)
    setError(null)
  }, [])

  const stopRecording = useCallback(() => {
    attemptRef.current?.stop()
  }, [])

  const startRecording = useCallback(async (options: AudioRecorderOptions = {}) => {
    const { deviceId, owner = "speech_playground", maxDurationMs, maxDurationOverrunMs = 0, maxBytes, signal } = options
    if (!mountedRef.current || attemptRef.current || signal?.aborted) return
    if (
      !Number.isFinite(maxDurationOverrunMs) || maxDurationOverrunMs < 0 ||
      (maxDurationMs !== undefined &&
        (!Number.isFinite(maxDurationMs) || maxDurationMs <= 0 || maxDurationMs + maxDurationOverrunMs > TIMER_DELAY_MAX_MS))
    ) {
      throw new RangeError("The recording duration limit is out of range.")
    }
    if (maxBytes !== undefined && (!Number.isSafeInteger(maxBytes) || maxBytes <= 0)) {
      throw new RangeError("The recording byte limit must be a positive integer.")
    }

    const coordinator = getGlobalAudioCaptureSessionCoordinator()
    const activeOwner = coordinator.getActiveOwner()
    if (activeOwner !== null) {
      throw createAudioCaptureBusyError(activeOwner)
    }
    coordinator.claim(owner)

    const scoped = signal !== undefined || maxDurationMs !== undefined || maxBytes !== undefined
    if (scoped || detachResultSignalRef.current) {
      clearRecording()
    } else {
      setError(null)
    }
    setStarting(true)

    let stream: MediaStream | null = null
    let recorder: MediaRecorder | null = null
    let progressTimer: ReturnType<typeof setInterval> | undefined
    let deadlineTimer: ReturnType<typeof setTimeout> | undefined
    let startedAt = 0
    let stoppedAt: number | undefined
    let bytes = 0
    const chunks: Blob[] = []

    const stopTracks = () => {
      stream?.getTracks().forEach((track) => track.stop())
      stream = null
    }

    const stopTimers = () => {
      clearInterval(progressTimer)
      clearTimeout(deadlineTimer)
    }

    const releaseCapture = () => {
      attemptRef.current = null
      stopTimers()
      chunks.length = 0
      if (recorder) {
        recorder.ondataavailable = null
        recorder.onerror = null
        recorder.onstop = null
        try {
          if (recorder.state !== "inactive") recorder.stop()
        } catch {
          // The browser may have stopped the recorder while capture was ending.
        }
        recorder = null
      }
      stopTracks()
      coordinator.release(owner)
    }

    const setIdle = () => {
      setStarting(false)
      setStatus("idle")
    }

    const detachSignal = () => {
      signal?.removeEventListener("abort", onAbort)
      if (detachResultSignalRef.current === detachSignal) {
        detachResultSignalRef.current = null
      }
    }

    const onAbort = () => {
      if (attemptRef.current === attempt) {
        attempt.dispose()
        setIdle()
      } else if (detachResultSignalRef.current !== detachSignal) {
        return
      }
      clearRecording()
    }

    const fail = (message: string) => {
      attempt.dispose()
      setIdle()
      if (scoped) {
        setBlob(null)
        setDurationMs(0)
      }
      setError(message)
    }

    const elapsedMs = () => performance.now() - startedAt
    const exceedsDuration = (duration: number) =>
      maxDurationMs !== undefined && duration > maxDurationMs + maxDurationOverrunMs
    const displayDuration = (duration: number) => Math.floor(Math.min(duration, maxDurationMs ?? Infinity))

    const attempt: CaptureAttempt = {
      stop() {
        if (!recorder || recorder.state === "inactive") return
        stoppedAt = elapsedMs()
        if (exceedsDuration(stoppedAt)) {
          fail(DURATION_LIMIT_ERROR)
          return
        }
        stopTimers()
        setDurationMs(displayDuration(stoppedAt))
        try {
          // Stop collecting before awaiting the final chunk from the encoder.
          recorder.stop()
          stopTracks()
        } catch {
          fail(RECORDING_ERROR)
        }
      },
      dispose() {
        detachSignal()
        releaseCapture()
      }
    }
    // Reserve before awaiting permission, including for a same-owner double start.
    attemptRef.current = attempt
    signal?.addEventListener("abort", onAbort, { once: true })

    try {
      const grantedStream = await navigator.mediaDevices.getUserMedia({
        audio: buildAudioConstraints(deviceId)
      })
      if (attemptRef.current !== attempt) {
        grantedStream.getTracks().forEach((track) => track.stop())
        return
      }
      stream = grantedStream

      const mediaRecorder = new MediaRecorder(stream)
      recorder = mediaRecorder
      mediaRecorder.ondataavailable = ({ data }) => {
        if (attemptRef.current !== attempt || data.size === 0) return
        if (exceedsDuration(stoppedAt ?? elapsedMs())) {
          fail(DURATION_LIMIT_ERROR)
          return
        }
        if (maxBytes !== undefined && data.size > maxBytes - bytes) {
          fail(SIZE_LIMIT_ERROR)
          return
        }
        bytes += data.size
        chunks.push(data)
      }
      mediaRecorder.onerror = () => {
        if (attemptRef.current === attempt) fail(RECORDING_ERROR)
      }
      mediaRecorder.onstop = () => {
        if (attemptRef.current !== attempt) return
        const duration = stoppedAt ?? elapsedMs()
        if (exceedsDuration(duration)) {
          fail(DURATION_LIMIT_ERROR)
          return
        }
        const recordedBlob = new Blob(chunks, {
          type: mediaRecorder.mimeType || "audio/webm"
        })
        releaseCapture()
        if (signal) detachResultSignalRef.current = detachSignal
        setIdle()
        setBlob(recordedBlob)
        setDurationMs(displayDuration(duration))
      }

      startedAt = performance.now()
      if (maxBytes === undefined) {
        mediaRecorder.start()
      } else {
        mediaRecorder.start(TIMER_INTERVAL_MS)
      }
      setStarting(false)
      setStatus("recording")
      progressTimer = setInterval(() => {
        setDurationMs(displayDuration(elapsedMs()))
      }, TIMER_INTERVAL_MS)
      if (maxDurationMs !== undefined) {
        // Allow a little scheduling delay before the hard duration check.
        const margin = Math.min(STOP_MARGIN_MS, maxDurationMs / 10)
        deadlineTimer = setTimeout(attempt.stop, maxDurationMs - margin)
      }
    } catch (cause) {
      if (attemptRef.current !== attempt) return
      fail(cause instanceof Error ? cause.message : RECORDING_ERROR)
      throw cause
    }
  }, [clearRecording])

  const loadBlob = useCallback((externalBlob: Blob, externalDurationMs: number) => {
    if (attemptRef.current) return false
    detachResultSignalRef.current?.()
    setError(null)
    setBlob(externalBlob)
    setDurationMs(externalDurationMs)
    return true
  }, [])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      attemptRef.current?.dispose()
      detachResultSignalRef.current?.()
    }
  }, [])

  return {
    status,
    starting,
    blob,
    durationMs,
    error,
    startRecording,
    stopRecording,
    clearRecording,
    loadBlob
  }
}
