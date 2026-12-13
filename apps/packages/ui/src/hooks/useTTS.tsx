import { browser } from "wxt/browser"
import { useEffect, useRef, useState } from "react"
import {
  getElevenLabsModel,
  getElevenLabsVoiceId,
  getOpenAITTSModel,
  getOpenAITTSVoice,
  getTldwTTSModel,
  getTldwTTSVoice,
  getVoice
} from "@/services/tts"
import { splitMessageContent } from "@/utils/tts"
import { resolveTtsProviderContext } from "@/services/tts-provider"
import {
  interruptBrowserSpeech,
  registerInterruptibleBrowserSpeech
} from "@/services/browser-speech"
import { useAntdNotification } from "./useAntdNotification"
import { useTranslation } from "react-i18next"
import { isChromiumTarget } from "@/config/platform"
import { saveTtsClip } from "@/db/dexie/tts-clips"
import type { TtsClipSegment } from "@/db/dexie/types"

export type TtsClipMeta = {
  historyId?: string | null
  serverChatId?: string | null
  messageId?: string | null
  serverMessageId?: string | null
  role?: "user" | "assistant" | "system"
  source?: "chat" | "selection"
}

export interface VoiceOptions {
  utterance: string
  saveClip?: boolean
  clipMeta?: TtsClipMeta
  /** Optional revision guard; returning false invalidates playback immediately (M07). */
  isRevisionCurrent?: () => boolean
}

let browserSpeechOwner: symbol | null = null

export const useTTS = ({ preserveBrowserSpeech = false } = {}) => {
  const [isSpeaking, setIsSpeaking] = useState(false)
  const [audioElement, setAudioElement] = useState<HTMLAudioElement | null>(
    null
  )
  // Refs (stable across renders) let cancel()/unmount always free the in-flight
  // segment: the current object URL, the current audio element, and a settler
  // that resolves the pending playAudio() promise so speak()'s loop unwinds.
  const currentUrlRef = useRef<string | null>(null)
  const currentAudioRef = useRef<HTMLAudioElement | null>(null)
  const settlePlaybackRef = useRef<(() => void) | null>(null)
  // Every async provider result and playback callback belongs to one speech call.
  // Cancelling or starting another call permanently retires that authority.
  const speechGenerationRef = useRef(0)
  const browserSpeech = useRef<symbol | null>(null)
  const notification = useAntdNotification()
  const { t } = useTranslation("playground")

  const speak = async ({
    utterance,
    saveClip,
    clipMeta,
    isRevisionCurrent
  }: VoiceOptions) => {
    cancel()
    const generation = speechGenerationRef.current
    const isCurrent = () =>
      generation === speechGenerationRef.current &&
      (isRevisionCurrent ? isRevisionCurrent() : true)
    let debugMeta: {
      provider?: string
      mimeType?: string
      size?: number
    } | null = null
    try {
      const resolveArrayBuffer = async (
        value: unknown
      ): Promise<ArrayBuffer | null> => {
        if (!value) return null
        if (value instanceof ArrayBuffer) return value
        if (
          typeof SharedArrayBuffer !== "undefined" &&
          value instanceof SharedArrayBuffer
        ) {
          return new Uint8Array(value).slice(0).buffer
        }
        if (ArrayBuffer.isView(value)) {
          const view = value as ArrayBufferView
          if (
            typeof SharedArrayBuffer !== "undefined" &&
            view.buffer instanceof SharedArrayBuffer
          ) {
            const copy = new Uint8Array(view.byteLength)
            copy.set(
              new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
            )
            return copy.buffer
          }
          if (view.buffer instanceof ArrayBuffer) {
            return view.buffer.slice(
              view.byteOffset,
              view.byteOffset + view.byteLength
            )
          }
        }
        if (value instanceof Blob) {
          return await value.arrayBuffer()
        }
        const tag = Object.prototype.toString.call(value)
        if (
          tag === "[object ArrayBuffer]" &&
          typeof (value as any).slice === "function"
        ) {
          return (value as any).slice(0)
        }
        if (
          Array.isArray(value) &&
          value.every((entry) => typeof entry === "number")
        ) {
          return new Uint8Array(value).buffer
        }
        if (typeof value === "object") {
          const record = value as Record<string, any>
          if (
            typeof record.byteLength === "number" &&
            typeof record.slice === "function"
          ) {
            try {
              const sliced = record.slice(0)
              if (
                typeof SharedArrayBuffer !== "undefined" &&
                sliced instanceof SharedArrayBuffer
              ) {
                return new Uint8Array(sliced).slice(0).buffer
              }
              return sliced
            } catch {
              // ignore and continue
            }
          }
          if (typeof record.arrayBuffer === "function") {
            return await record.arrayBuffer()
          }
          if (record.data !== undefined) {
            const nested = await resolveArrayBuffer(record.data)
            if (nested) return nested
          }
          if (record.buffer !== undefined) {
            const nested = await resolveArrayBuffer(record.buffer)
            if (nested) return nested
          }
        }
        return null
      }

      const resolveProviderMeta = async (providerName: string) => {
        switch (providerName) {
          case "tldw":
            return {
              model: await getTldwTTSModel(),
              voice: await getTldwTTSVoice()
            }
          case "openai":
            return {
              model: await getOpenAITTSModel(),
              voice: await getOpenAITTSVoice()
            }
          case "elevenlabs":
            return {
              model: await getElevenLabsModel(),
              voice: await getElevenLabsVoiceId()
            }
          default:
            return {}
        }
      }

      let context = await resolveTtsProviderContext(utterance)
      if (!isCurrent()) return

      if (context.provider === "tldw") {
        const resolvedFormat = context.formatInfo?.resolved || "mp3"
        const mimeType = (() => {
          switch (resolvedFormat) {
            case "wav":
              return "audio/wav"
            case "opus":
              return "audio/opus"
            case "aac":
              return "audio/aac"
            case "flac":
              return "audio/flac"
            case "pcm":
              return "audio/L16; rate=24000; channels=1"
            case "mp3":
            default:
              return "audio/mpeg"
          }
        })()
        const probe = new Audio()
        const canPlay = probe.canPlayType(mimeType)
        if (!canPlay && resolvedFormat !== "mp3") {
          context = await resolveTtsProviderContext(utterance, {
            tldwResponseFormat: "mp3"
          })
          if (!isCurrent()) return
        }
      }

      const {
        provider,
        utterance: processedUtterance,
        playbackSpeed,
        synthesize,
        supported
      } = context

      const shouldSaveClip = Boolean(saveClip && provider !== "browser")
      const clipId = shouldSaveClip ? crypto.randomUUID() : null
      const savedSegments: TtsClipSegment[] = []
      let clipFormat: string | undefined
      let clipMimeType: string | undefined
      const requestedBackend = context.cacheSettings?.backend || undefined
      const providerMeta = shouldSaveClip
        ? await resolveProviderMeta(provider)
        : {}
      if (!isCurrent()) return

      if (!supported) {
        throw new Error(`Unsupported TTS provider: ${provider}`)
      }

      if (provider === "browser") {
        const voice = await getVoice()
        if (!isCurrent()) return
        const extensionTts = isChromiumTarget && browser.runtime?.id ? browser.tts : null
        const synthesis = typeof window === "undefined" ? null : window.speechSynthesis
        if (preserveBrowserSpeech) {
          if (browserSpeechOwner) return
          const busy = extensionTts
            ? await extensionTts.isSpeaking()
            : synthesis?.speaking || synthesis?.pending
          if (busy || browserSpeechOwner || !isCurrent()) return
        } else {
          interruptBrowserSpeech()
        }
        const owner = Symbol()
        await new Promise<void>((resolve, reject) => {
          let done = false
          let cleanup = () => {}
          const release = preserveBrowserSpeech
            ? registerInterruptibleBrowserSpeech(cancel)
            : undefined
          const finish = (error?: Error) => {
            if (done) return
            done = true
            if (settlePlaybackRef.current === settle)
              settlePlaybackRef.current = null
            cleanup()
            release?.()
            if (browserSpeechOwner === owner) browserSpeechOwner = null
            if (browserSpeech.current === owner) browserSpeech.current = null
            if (error) reject(error)
            else resolve()
          }
          const settle = () => finish()
          settlePlaybackRef.current = settle
          browserSpeechOwner = owner
          browserSpeech.current = owner
          // The web shim has a no-op tts object; use native speech outside an extension.
          if (extensionTts) {
            void Promise.resolve(extensionTts.speak(processedUtterance, {
              voiceName: voice,
              rate: playbackSpeed,
              onEvent(event) {
                if (done || !isCurrent()) return
                if (event.type === "start") {
                  setIsSpeaking(true)
                } else if (event.type === "error") {
                  finish(
                    new Error(event.errorMessage || "Browser speech failed")
                  )
                } else if (
                  ["end", "interrupted", "cancelled"].includes(event.type)
                ) {
                  finish()
                }
              }
            })).catch((error: Error) => finish(error))
          } else if (synthesis) {
            const synthesisUtterance = new SpeechSynthesisUtterance(
              processedUtterance
            )
            synthesisUtterance.rate = playbackSpeed
            synthesisUtterance.onstart = () => {
              if (!done && isCurrent()) setIsSpeaking(true)
            }
            synthesisUtterance.onend = () => finish()
            synthesisUtterance.onerror = (event) => {
              if (isCurrent())
                finish(new Error(event.error || "Browser speech failed"))
            }
            let voicesChanged: (() => void) | null = null
            cleanup = () => {
              synthesisUtterance.onstart = null
              synthesisUtterance.onend = null
              synthesisUtterance.onerror = null
              if (
                voicesChanged &&
                synthesis.onvoiceschanged === voicesChanged
              ) {
                synthesis.onvoiceschanged = null
              }
            }
            const voices = synthesis.getVoices()
            const selectedVoice = voices.find((v) => v.name === voice)
            if (selectedVoice) {
              synthesisUtterance.voice = selectedVoice
            } else {
              voicesChanged = () => {
                if (!isCurrent()) return
                const updatedVoices = synthesis.getVoices()
                const newVoice = updatedVoices.find((v) => v.name === voice)
                if (newVoice) {
                  synthesisUtterance.voice = newVoice
                }
              }
              synthesis.onvoiceschanged = voicesChanged
            }
            synthesis.speak(synthesisUtterance)
          } else finish()
        })
        if (isCurrent()) setIsSpeaking(false)
        return
      }

      if (!synthesize) {
        throw new Error(`Unsupported TTS provider: ${provider}`)
      }

      const synthesizeSegment = synthesize
      type AudioResult = Awaited<ReturnType<typeof synthesizeSegment>>
      const sentences = splitMessageContent(processedUtterance)
      let nextAudioData: AudioResult | null = null
      let nextAudioPromise: Promise<AudioResult> | null = null

      for (let i = 0; i < sentences.length; i++) {
        if (!isCurrent()) return
        setIsSpeaking(true)

        let currentAudioData: AudioResult
        if (nextAudioData) {
          currentAudioData = nextAudioData
          nextAudioData = null
        } else {
          currentAudioData = await synthesizeSegment(sentences[i])
        }
        if (!isCurrent()) return

        const resolvedBuffer = await resolveArrayBuffer(
          (currentAudioData as any)?.buffer ?? currentAudioData
        )
        if (!isCurrent()) return
        if (!resolvedBuffer) {
          throw new Error("TTS returned an invalid audio buffer.")
        }
        if (resolvedBuffer.byteLength === 0) {
          throw new Error("TTS returned an empty audio buffer.")
        }

        debugMeta = {
          provider,
          mimeType: currentAudioData.mimeType || "audio/mpeg",
          size: resolvedBuffer.byteLength
        }
        const blob = new Blob([resolvedBuffer], {
          type: currentAudioData.mimeType || "audio/mpeg"
        })
        if (shouldSaveClip && clipId) {
          const formatValue =
            currentAudioData.format || context.formatInfo?.resolved || "mp3"
          const mimeValue = currentAudioData.mimeType || "audio/mpeg"
          if (!clipFormat) clipFormat = formatValue
          if (!clipMimeType) clipMimeType = mimeValue
          const hasGatewayMetadata = Boolean(
            requestedBackend ||
            currentAudioData.actualBackend ||
            currentAudioData.fallbackUsed
          )
          savedSegments.push({
            id: `${clipId}:${i}`,
            index: i,
            text: sentences[i],
            format: formatValue,
            mimeType: mimeValue,
            blob,
            sizeBytes: blob.size,
            ...(hasGatewayMetadata
              ? {
                  actualBackend: currentAudioData.actualBackend,
                  fallbackUsed: Boolean(currentAudioData.fallbackUsed)
                }
              : {})
          })
        }
        const url = URL.createObjectURL(blob)
        currentUrlRef.current = url
        const audio = new Audio(url)
        audio.playbackRate = playbackSpeed

        const canPlay = audio.canPlayType(currentAudioData.mimeType)
        if (!canPlay) {
          URL.revokeObjectURL(url)
          currentUrlRef.current = null
          throw new Error(
            `Your browser cannot play ${currentAudioData.mimeType}. Try MP3 or WAV.`
          )
        }

        currentAudioRef.current = audio
        setAudioElement(audio)

        let settleSegment: (() => void) | null = null
        const playAudio = () =>
          new Promise<void>((resolve, reject) => {
            let done = false
            const finish = (err?: unknown) => {
              if (done) return
              done = true
              if (settlePlaybackRef.current === settleSegment)
                settlePlaybackRef.current = null
              audio.onended = null
              audio.onerror = null
              if (err) reject(err)
              else resolve()
            }
            // Allow cancel()/unmount to resolve this promise even though
            // audio.pause() fires neither onended nor onerror.
            settleSegment = () => finish()
            settlePlaybackRef.current = settleSegment
            audio.onended = () => finish()
            audio.onerror = () =>
              finish(
                audio.error || new Error("Audio playback failed to start.")
              )
            const playPromise = audio.play()
            if (playPromise && typeof playPromise.catch === "function") {
              playPromise.catch((err) => finish(err))
            }
          })

        try {
          nextAudioPromise =
            i < sentences.length - 1
              ? synthesizeSegment(sentences[i + 1])
              : null
          await Promise.all([
            playAudio(),
            nextAudioPromise?.then((data) => {
              if (isCurrent()) nextAudioData = data
            }) || Promise.resolve()
          ])
        } finally {
          settleSegment?.()
          audio.pause()
          if (currentAudioRef.current === audio) currentAudioRef.current = null
          if (currentUrlRef.current === url) {
            URL.revokeObjectURL(url)
            currentUrlRef.current = null
          }
        }
      }

      if (shouldSaveClip && clipId && savedSegments.length > 0 && isCurrent()) {
        const textPreview = processedUtterance.replace(/\s+/g, " ").trim()
        const preview =
          textPreview.length > 160
            ? `${textPreview.slice(0, 157)}...`
            : textPreview
        const totalBytes = savedSegments.reduce(
          (sum, segment) => sum + segment.sizeBytes,
          0
        )
        const actualBackends = Array.from(
          new Set(
            savedSegments
              .map((segment) => segment.actualBackend)
              .filter((backend): backend is string => Boolean(backend))
          )
        )
        const fallbackUsed = savedSegments.some(
          (segment) => segment.fallbackUsed
        )
        const hasGatewayMetadata = Boolean(
          requestedBackend || actualBackends.length || fallbackUsed
        )
        try {
          await saveTtsClip({
            id: clipId,
            createdAt: Date.now(),
            provider,
            model: providerMeta.model ?? null,
            voice: providerMeta.voice ?? null,
            format: clipFormat || context.formatInfo?.resolved,
            mimeType: clipMimeType,
            playbackSpeed,
            ...(requestedBackend ? { requestedBackend } : {}),
            ...(actualBackends.length ? { actualBackends } : {}),
            ...(hasGatewayMetadata ? { fallbackUsed } : {}),
            utterance: processedUtterance,
            textPreview: preview,
            totalBytes,
            segments: savedSegments,
            source: clipMeta?.source,
            role: clipMeta?.role,
            historyId: clipMeta?.historyId ?? null,
            serverChatId: clipMeta?.serverChatId ?? null,
            messageId: clipMeta?.messageId ?? null,
            serverMessageId: clipMeta?.serverMessageId ?? null
          })
        } catch (error) {
          console.error("[tldw][tts] Failed to save clip", error)
        }
      }

      if (!isCurrent()) return
      currentAudioRef.current = null
      setIsSpeaking(false)
      setAudioElement(null)
    } catch (error) {
      if (!isCurrent()) return
      cancel()
      // eslint-disable-next-line no-console
      console.error("[tldw][tts] Playback failed", error, debugMeta)
      notification.error({
        message: t("tts.playErrorTitle", "Error"),
        description:
          error instanceof Error
            ? error.message
            : t(
                "tts.playErrorDescription",
                "Something went wrong while trying to play the audio"
              )
      })
    }
  }

  const cancel = () => {
    const ownsBrowserSpeech =
      browserSpeech.current !== null && browserSpeech.current === browserSpeechOwner
    speechGenerationRef.current++

    // Settle the in-flight playAudio() promise so speak()'s loop unwinds and its
    // `finally { URL.revokeObjectURL }` runs (pause() alone fires no event).
    const settle = settlePlaybackRef.current
    settlePlaybackRef.current = null
    if (settle) settle()

    // Free the current segment URL directly as a safety net (idempotent with the
    // finally block; double-revoke is harmless).
    if (currentUrlRef.current) {
      try {
        URL.revokeObjectURL(currentUrlRef.current)
      } catch {}
      currentUrlRef.current = null
    }

    // Prefer the ref (stable) so unmount can stop the latest audio even when the
    // captured `audioElement` state closure is stale.
    const activeAudio = currentAudioRef.current || audioElement
    if (activeAudio) {
      try {
        activeAudio.pause()
        activeAudio.currentTime = 0
      } catch {}
      currentAudioRef.current = null
      setAudioElement(null)
      setIsSpeaking(false)
      return
    }

    if (!preserveBrowserSpeech || ownsBrowserSpeech) {
      browserSpeechOwner = null
      if (isChromiumTarget && browser.runtime?.id && browser.tts) {
        browser.tts.stop()
      } else if (typeof window !== "undefined" && window.speechSynthesis) {
        window.speechSynthesis.cancel()
      }
    }
    setIsSpeaking(false)
  }

  useEffect(() => {
    return () => {
      cancel()
    }
  }, [])

  return {
    speak,
    cancel,
    isSpeaking
  }
}
