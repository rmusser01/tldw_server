import { useCallback, useLayoutEffect, useRef } from "react"
import { useTranslation } from "react-i18next"
import { resolveTtsProviderContext } from "@/services/tts-provider"
import { applyVoiceSpeedOverrides, type TtsVoiceConfig } from "@/utils/tts-speed"
import { useAntdNotification } from "./useAntdNotification"
import { useAudiobookStudioStore, type AudioChapter } from "@/store/audiobook-studio"

type GenerateAllOptions = {
  chapters: AudioChapter[]
  overrides?: TtsVoiceConfig
  onChapterStart?: (chapterId: string) => void
  onChapterComplete?: (chapterId: string) => void
  onChapterError?: (chapterId: string, error: Error) => void
}

const resolveAudioExtension = (type: string) => {
  const normalized = type.toLowerCase()
  if (normalized.includes("wav")) return "wav"
  if (normalized.includes("opus")) return "opus"
  if (normalized.includes("aac")) return "aac"
  if (normalized.includes("flac")) return "flac"
  if (normalized.includes("pcm") || normalized.includes("l16")) return "pcm"
  if (normalized.includes("ogg")) return "ogg"
  return "mp3"
}

type GenerationRun = {
  controller: AbortController
  chapter: AudioChapter | null
  bulk: boolean
}

function readDuration(url: string, signal: AbortSignal): Promise<number> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted()
    const audio = new Audio(url)
    const clean = () => {
      audio.removeEventListener("loadedmetadata", loaded)
      audio.removeEventListener("error", failed)
      signal.removeEventListener("abort", aborted)
    }
    const loaded = () => {
      clean()
      resolve(audio.duration)
    }
    const failed = () => {
      clean()
      resolve(0)
    }
    const aborted = () => {
      clean()
      audio.removeAttribute("src")
      audio.load()
      reject(signal.reason)
    }
    signal.addEventListener("abort", aborted, { once: true })
    audio.addEventListener("loadedmetadata", loaded)
    audio.addEventListener("error", failed)
  })
}

export const useAudiobookGeneration = () => {
  const { t } = useTranslation(["playground", "audiobook"])
  const notification = useAntdNotification()
  const active = useRef<GenerationRun | null>(null)
  const cancelGeneration = useCallback(() => {
    const run = active.current
    if (!run) return
    active.current = null
    run.controller.abort()
    const store = useAudiobookStudioStore.getState()
    if (run.chapter) {
      store.updateChapter(run.chapter.id, {
        status: run.chapter.status === "completed" ? "completed" : "pending",
        errorMessage: undefined
      })
      if (store.currentGeneratingId === run.chapter.id) store.setCurrentGeneratingId(null)
    }
    if (run.bulk) {
      store.setIsGenerating(false)
      store.setGenerationQueue([])
    }
  }, [])
  useLayoutEffect(() => cancelGeneration, [cancelGeneration])

  const generateChapter = useCallback(
    async (run: GenerationRun, chapter: AudioChapter, overrides?: TtsVoiceConfig) => {
      const signal = run.controller.signal
      signal.throwIfAborted()
      const store = useAudiobookStudioStore.getState()
      run.chapter = chapter
      store.setCurrentGeneratingId(chapter.id)
      store.updateChapter(chapter.id, { status: "generating", errorMessage: undefined })
      let candidateUrl: string | undefined
      try {
        const config = applyVoiceSpeedOverrides({ ...chapter.voiceConfig, ...overrides })
        const context = await resolveTtsProviderContext(chapter.content, config)
        signal.throwIfAborted()
        if (!context.supported)
          throw new Error(`TTS provider "${context.provider}" is not supported`)
        if (context.provider === "browser") {
          notification.warning({
            message: t("audiobook:browserTtsWarning", "Browser TTS cannot export audio"),
            description: t(
              "audiobook:browserTtsWarningDesc",
              "Browser TTS streams audio directly and cannot be saved. Please switch to a different TTS provider for audiobook generation."
            )
          })
          store.updateChapter(chapter.id, { status: "pending" })
          return false
        }
        if (!context.synthesize) throw new Error("TTS synthesis function not available")
        const result = await context.synthesize(context.utterance, { signal })
        signal.throwIfAborted()
        const blob = new Blob([result.buffer], { type: result.mimeType })
        candidateUrl = URL.createObjectURL(blob)
        const duration = await readDuration(candidateUrl, signal)
        signal.throwIfAborted()
        const requestedBackend = context.cacheSettings?.backend || undefined
        store.updateChapter(chapter.id, {
          status: "completed",
          audioBlob: blob,
          audioUrl: candidateUrl,
          audioDuration: duration,
          requestedBackend,
          actualBackend: result.actualBackend,
          fallbackUsed:
            requestedBackend || result.actualBackend || result.fallbackUsed
              ? Boolean(result.fallbackUsed)
              : undefined
        })
        candidateUrl = undefined
        if (chapter.audioUrl) URL.revokeObjectURL(chapter.audioUrl)
        return true
      } catch (error) {
        if (signal.aborted) return false
        const errorMessage = error instanceof Error ? error.message : "Unknown error"
        store.updateChapter(chapter.id, { status: "error", errorMessage })
        throw error
      } finally {
        if (candidateUrl) URL.revokeObjectURL(candidateUrl)
        run.chapter = null
        if (
          active.current === run &&
          useAudiobookStudioStore.getState().currentGeneratingId === chapter.id
        ) {
          store.setCurrentGeneratingId(null)
        }
      }
    },
    [notification, t]
  )

  const generateSingleChapter = useCallback(
    async (chapter: AudioChapter, overrides?: TtsVoiceConfig) => {
      cancelGeneration()
      const run: GenerationRun = { controller: new AbortController(), chapter: null, bulk: false }
      active.current = run
      try {
        return await generateChapter(run, chapter, overrides)
      } catch {
        return false
      } finally {
        if (active.current === run) active.current = null
      }
    },
    [cancelGeneration, generateChapter]
  )

  const generateAllChapters = useCallback(
    async ({
      chapters,
      overrides,
      onChapterStart,
      onChapterComplete,
      onChapterError
    }: GenerateAllOptions) => {
      const pending = chapters.filter(
        (chapter) => chapter.status === "pending" || chapter.status === "error"
      )
      if (!pending.length) return { success: 0, failed: 0 }
      cancelGeneration()
      const run: GenerationRun = { controller: new AbortController(), chapter: null, bulk: true }
      const { signal } = run.controller
      active.current = run
      const store = useAudiobookStudioStore.getState()
      store.setIsGenerating(true)
      store.setGenerationQueue(pending.map((chapter) => chapter.id))
      let success = 0
      let failed = 0
      try {
        for (const chapter of pending) {
          if (signal.aborted) break
          onChapterStart?.(chapter.id)
          try {
            if (await generateChapter(run, chapter, overrides)) {
              success++
              onChapterComplete?.(chapter.id)
            }
          } catch (error) {
            if (signal.aborted) break
            failed++
            onChapterError?.(
              chapter.id,
              error instanceof Error ? error : new Error("Unknown error")
            )
          }
          if (signal.aborted) break
          store.setGenerationQueue(
            useAudiobookStudioStore.getState().generationQueue.filter((id) => id !== chapter.id)
          )
        }
      } finally {
        if (active.current === run) {
          active.current = null
          store.setIsGenerating(false)
          store.setGenerationQueue([])
        }
      }
      return { success, failed }
    },
    [cancelGeneration, generateChapter]
  )

  const downloadChapter = useCallback(
    (chapter: AudioChapter, filename?: string) => {
      if (!chapter.audioBlob || !chapter.audioUrl) {
        notification.warning({
          message: t("audiobook:noAudioToDownload", "No audio to download"),
          description: t("audiobook:generateFirst", "Generate the chapter audio first.")
        })
        return
      }

      const extension = resolveAudioExtension(chapter.audioBlob.type)
      const name = filename || `${chapter.title.replace(/[^a-zA-Z0-9]/g, "_")}.${extension}`

      const a = document.createElement("a")
      a.href = chapter.audioUrl
      a.download = name
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
    },
    [notification, t]
  )

  const downloadAllChapters = useCallback(
    (chapters: AudioChapter[], projectTitle?: string) => {
      const completedChapters = chapters
        .filter((ch) => ch.status === "completed" && ch.audioBlob)
        .sort((a, b) => a.order - b.order)

      if (completedChapters.length === 0) {
        notification.warning({
          message: t("audiobook:noChaptersToDownload", "No chapters to download"),
          description: t("audiobook:generateChaptersFirst", "Generate chapter audio first.")
        })
        return
      }

      const prefix = projectTitle?.replace(/[^a-zA-Z0-9]/g, "_") || "audiobook"

      completedChapters.forEach((chapter, idx) => {
        const extension = resolveAudioExtension(chapter.audioBlob?.type || "")
        const name = `${prefix}_${String(idx + 1).padStart(2, "0")}_${chapter.title.replace(/[^a-zA-Z0-9]/g, "_")}.${extension}`
        downloadChapter(chapter, name)
      })
    },
    [downloadChapter, notification, t]
  )

  return {
    generateSingleChapter,
    generateAllChapters,
    cancelGeneration,
    downloadChapter,
    downloadAllChapters
  }
}
