import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { useTTS } from "@/hooks/useTTS"
import { resolveTtsProviderContext } from "@/services/tts-provider"
import { getVoice } from "@/services/tts"
import { interruptBrowserSpeech, speakBrowserUtterance } from "@/services/browser-speech"

const mocks = vi.hoisted(() => ({
  runtime: {} as { id?: string },
  browserSpeak: vi.fn(),
  browserStop: vi.fn(),
  browserIsSpeaking: vi.fn(async () => false),
  errorToast: vi.fn(),
  synthesize: vi.fn(async () => ({
    buffer: new ArrayBuffer(8),
    mimeType: "audio/mpeg",
    format: "mp3"
  }))
}))

vi.mock("@/services/tts-provider", () => ({
  resolveTtsProviderContext: vi.fn(async () => ({
    provider: "openai",
    utterance: "Hello world.",
    normalizeText: (text: string) => text,
    playbackSpeed: 1,
    synthesize: mocks.synthesize,
    supported: true,
    formatInfo: { resolved: "mp3" }
  }))
}))

vi.mock("@/utils/tts", () => ({
  splitMessageContent: () => ["Hello world."]
}))

vi.mock("@/services/tts", () => ({
  getElevenLabsModel: vi.fn(async () => "el-model"),
  getElevenLabsVoiceId: vi.fn(async () => "el-voice"),
  getOpenAITTSModel: vi.fn(async () => "oa-model"),
  getOpenAITTSVoice: vi.fn(async () => "oa-voice"),
  getTldwTTSModel: vi.fn(async () => "tldw-model"),
  getTldwTTSVoice: vi.fn(async () => "tldw-voice"),
  getVoice: vi.fn(async () => "voice")
}))

vi.mock("@/config/platform", () => ({ isChromiumTarget: true }))
vi.mock("wxt/browser", () => ({
  browser: {
    runtime: mocks.runtime,
    tts: {
      speak: mocks.browserSpeak,
      stop: mocks.browserStop,
      isSpeaking: mocks.browserIsSpeaking
    }
  }
}))

vi.mock("@/db/dexie/tts-clips", () => ({ saveTtsClip: vi.fn() }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue: string }) =>
      (typeof fallback === "string" ? fallback : fallback?.defaultValue) ?? key
  })
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    error: mocks.errorToast,
    warning: vi.fn(),
    success: vi.fn(),
    info: vi.fn(),
    open: vi.fn()
  })
}))

// Audio whose play() never settles, simulating playback still in progress when
// the user hits Stop.
class HangingAudio {
  src: string
  playbackRate = 1
  currentTime = 0
  onended: (() => void) | null = null
  onerror: (() => void) | null = null
  error: unknown = null
  constructor(src?: string) {
    this.src = src ?? ""
  }
  canPlayType() {
    return "probably"
  }
  play() {
    return new Promise<void>(() => {})
  }
  pause() {}
}

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}
const audioResult = () => ({
  buffer: new ArrayBuffer(8),
  mimeType: "audio/mpeg",
  format: "mp3"
})

describe("useTTS cancel-during-playback", () => {
  afterEach(() => {
    delete mocks.runtime.id
    mocks.browserSpeak.mockReset()
    mocks.browserIsSpeaking.mockReset().mockResolvedValue(false)
    vi.clearAllMocks()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it("uses shared request recovery when the speech service refuses Read aloud", async () => {
    mocks.synthesize.mockRejectedValueOnce(Object.assign(new Error("Private speech API response"), { status: 429 }))
    const { result } = renderHook(() => useTTS())

    await act(async () => { await result.current.speak({ utterance: "Hello world." }) })

    expect(mocks.errorToast).toHaveBeenCalledWith({
      message: "Error",
      description: "Could not read this text aloud. Wait a moment and try again."
    })
    expect(result.current.isSpeaking).toBe(false)
  })

  it("explains missing provider setup without exposing configuration details", async () => {
    vi.mocked(resolveTtsProviderContext).mockRejectedValueOnce(new Error("Missing ElevenLabs configuration"))
    const { result } = renderHook(() => useTTS())

    await act(async () => { await result.current.speak({ utterance: "Hello world." }) })

    expect(mocks.errorToast).toHaveBeenCalledWith({
      message: "Error",
      description: "Could not read this text aloud. Check the speech provider, its credentials, and the voice in Settings."
    })
  })

  it("shares browser playback recovery with saved audio clips", async () => {
    class BlockedAudio extends HangingAudio {
      play() {
        return Promise.reject(new DOMException("Private playback diagnostic", "NotAllowedError"))
      }
    }
    vi.stubGlobal("Audio", BlockedAudio)
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:read-aloud")
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    const { result } = renderHook(() => useTTS())

    await act(async () => { await result.current.speak({ utterance: "Hello world." }) })

    expect(mocks.errorToast).toHaveBeenCalledWith({
      message: "Error",
      description: "Could not read this text aloud. Allow audio playback in your browser, then try again."
    })
    expect(revoke).toHaveBeenCalledWith("blob:read-aloud")
  })

  it("suggests another speech provider or format when audio cannot play", async () => {
    class UnsupportedAudio extends HangingAudio {
      canPlayType() { return "" }
    }
    vi.stubGlobal("Audio", UnsupportedAudio)
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:unsupported-read-aloud")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    const { result } = renderHook(() => useTTS())

    await act(async () => { await result.current.speak({ utterance: "Hello world." }) })

    expect(mocks.errorToast).toHaveBeenCalledWith({
      message: "Error",
      description: "Could not read this text aloud. Try another speech provider or choose MP3 or WAV in Settings."
    })
  })

  it("keeps a canceled Read aloud request quiet when synthesis rejects later", async () => {
    let rejectSpeech!: (error: unknown) => void
    mocks.synthesize.mockReturnValueOnce(new Promise<ReturnType<typeof audioResult>>((_resolve, reject) => {
      rejectSpeech = reject
    }))
    const { result } = renderHook(() => useTTS())
    let pending!: Promise<void>
    await act(async () => { pending = result.current.speak({ utterance: "Hello world." }) })
    expect(mocks.synthesize).toHaveBeenCalledOnce()

    act(() => result.current.cancel())
    await act(async () => {
      rejectSpeech(new Error("Private late speech error"))
      await pending
    })

    expect(mocks.errorToast).not.toHaveBeenCalled()
  })

  it("uses the extension browser TTS abstraction and stops it on cancellation", async () => {
    mocks.runtime.id = "extension-id"
    vi.stubGlobal("chrome", undefined)
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "Hello world.",
      normalizeText: (text: string) => text,
      playbackSpeed: 1,
      supported: true
    })
    const { result } = renderHook(() => useTTS())
    let speaking!: Promise<void>
    act(() => { speaking = result.current.speak({ utterance: "Hello world." }) })
    await waitFor(() => expect(mocks.browserSpeak).toHaveBeenCalled())
    const options = mocks.browserSpeak.mock.calls[0][1]
    act(() => options.onEvent({ type: "start" }))
    expect(result.current.isSpeaking).toBe(true)
    await act(async () => { result.current.cancel(); await speaking })
    expect(mocks.browserStop).toHaveBeenCalled()
    expect(result.current.isSpeaking).toBe(false)
  })

  it("does not start or stop browser speech while another surface is speaking", async () => {
    mocks.runtime.id = "extension-id"
    mocks.browserIsSpeaking.mockResolvedValueOnce(true)
    mocks.browserSpeak.mockImplementationOnce((_text, options) => {
      queueMicrotask(() => options.onEvent({ type: "end" }))
    })
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "Guide narration",
      normalizeText: (text: string) => text,
      playbackSpeed: 1,
      supported: true
    })
    const { result, unmount } = renderHook(() => useTTS({ preserveBrowserSpeech: true }))
    await act(async () => { await result.current.speak({ utterance: "Guide narration" }) })
    unmount()
    expect(mocks.browserSpeak).not.toHaveBeenCalled()
    expect(mocks.browserStop).not.toHaveBeenCalled()
  })

  it("leaves existing WebUI browser speech alone", async () => {
    const speak = vi.fn()
    const cancel = vi.fn()
    vi.stubGlobal("speechSynthesis", { speaking: true, pending: false, speak, cancel })
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "Guide narration",
      normalizeText: (text: string) => text,
      playbackSpeed: 1,
      supported: true
    })
    const { result, unmount } = renderHook(() => useTTS({ preserveBrowserSpeech: true }))
    await act(async () => { await result.current.speak({ utterance: "Guide narration" }) })
    unmount()
    expect(speak).not.toHaveBeenCalled()
    expect(cancel).not.toHaveBeenCalled()
  })

  it("preserves foreground speech that starts after guide narration", async () => {
    const queued: string[] = []
    const speak = vi.fn((utterance: SpeechSynthesisUtterance) => queued.push(utterance.text))
    const cancel = vi.fn(() => queued.splice(0))
    vi.stubGlobal("SpeechSynthesisUtterance", class {
      constructor(readonly text: string) {}
    })
    vi.stubGlobal("speechSynthesis", {
      speaking: false,
      pending: false,
      speak,
      cancel,
      getVoices: () => []
    })
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "Guide narration",
      normalizeText: (text: string) => text,
      playbackSpeed: 1,
      supported: true
    })
    const { result, unmount } = renderHook(() => useTTS({ preserveBrowserSpeech: true }))
    let speaking!: Promise<void>
    act(() => { speaking = result.current.speak({ utterance: "Guide narration" }) })
    await waitFor(() => expect(queued).toEqual(["Guide narration"]))
    await act(async () => {
      speakBrowserUtterance(window.speechSynthesis, new SpeechSynthesisUtterance("Read along"))
      await speaking
    })
    unmount()
    expect(queued).toEqual(["Read along"])
    expect(cancel).toHaveBeenCalledOnce()
  })

  it("stops only its own browser narration when canceled", async () => {
    mocks.runtime.id = "extension-id"
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "Guide narration",
      normalizeText: (text: string) => text,
      playbackSpeed: 1,
      supported: true
    })
    const { result, unmount } = renderHook(() => useTTS({ preserveBrowserSpeech: true }))
    let speaking!: Promise<void>
    act(() => { speaking = result.current.speak({ utterance: "Guide narration" }) })
    await waitFor(() => expect(mocks.browserSpeak).toHaveBeenCalledOnce())
    expect(mocks.browserStop).not.toHaveBeenCalled()
    await act(async () => { result.current.cancel(); await speaking })
    unmount()
    expect(mocks.browserStop).toHaveBeenCalledOnce()
  })

  it("frees the segment object URL and settles the playback promise when cancelled mid-playback", async () => {
    const createObjectURLSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:seg-0")
    const revokeSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {})
    vi.stubGlobal("Audio", HangingAudio)

    const { result } = renderHook(() => useTTS())

    let speakPromise: Promise<void> | undefined
    act(() => {
      speakPromise = result.current.speak({ utterance: "Hello world." })
    })

    // Wait until playback has actually started (object URL created for the segment).
    await waitFor(() => expect(createObjectURLSpy).toHaveBeenCalled())
    expect(revokeSpy).not.toHaveBeenCalled()

    // Stop mid-playback: the URL must be revoked and the in-flight promise settled.
    act(() => {
      result.current.cancel()
    })

    expect(revokeSpy).toHaveBeenCalledWith("blob:seg-0")

    // The generator must unwind rather than hang forever.
    await act(async () => {
      await speakPromise
    })

    expect(result.current.isSpeaking).toBe(false)
  })

  it("does not start synthesis after cancellation while provider settings are loading", async () => {
    const context =
      deferred<Awaited<ReturnType<typeof resolveTtsProviderContext>>>()
    vi.mocked(resolveTtsProviderContext).mockReturnValueOnce(context.promise)
    const create = vi.spyOn(URL, "createObjectURL")
    const { result } = renderHook(() => useTTS())
    let pending!: Promise<void>
    act(() => {
      pending = result.current.speak({ utterance: "old" })
      result.current.cancel()
    })
    await act(async () => {
      context.resolve({
        provider: "openai",
        utterance: "old",
        normalizeText: (text: string) => text,
        playbackSpeed: 1,
        supported: true,
        synthesize: mocks.synthesize
      })
      await pending
    })
    expect(mocks.synthesize).not.toHaveBeenCalled()
    expect(create).not.toHaveBeenCalled()
  })

  it.each(["cancel", "unmount"] as const)(
    "does not create or play delayed audio after %s",
    async (action) => {
      const synthesis = deferred<ReturnType<typeof audioResult>>()
      mocks.synthesize.mockReturnValueOnce(synthesis.promise)
      const create = vi
        .spyOn(URL, "createObjectURL")
        .mockReturnValue("blob:late")
      const play = vi
        .spyOn(HangingAudio.prototype, "play")
        .mockImplementation(function () {
          queueMicrotask(() => this.onended?.())
          return Promise.resolve()
        })
      vi.stubGlobal("Audio", HangingAudio)
      const { result, unmount } = renderHook(() => useTTS())
      let pending!: Promise<void>
      act(() => {
        pending = result.current.speak({ utterance: "old" })
      })
      await waitFor(() => expect(mocks.synthesize).toHaveBeenCalled())
      act(() => {
        if (action === "cancel") result.current.cancel()
        else unmount()
      })
      await act(async () => {
        synthesis.resolve(audioResult())
        await pending
      })
      expect(create).not.toHaveBeenCalled()
      expect(play).not.toHaveBeenCalled()
    }
  )

  it("does not let superseded synthesis play or clear the newer playback state", async () => {
    const oldSynthesis = deferred<ReturnType<typeof audioResult>>()
    mocks.synthesize.mockReturnValueOnce(oldSynthesis.promise)
    const create = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:new")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    const play = vi.spyOn(HangingAudio.prototype, "play")
    vi.stubGlobal("Audio", HangingAudio)
    const { result } = renderHook(() => useTTS())
    let oldSpeak!: Promise<void>
    let newSpeak!: Promise<void>
    act(() => {
      oldSpeak = result.current.speak({ utterance: "old" })
    })
    await waitFor(() => expect(mocks.synthesize).toHaveBeenCalledTimes(1))
    act(() => {
      newSpeak = result.current.speak({ utterance: "new" })
    })
    await waitFor(() => expect(play).toHaveBeenCalledTimes(1))
    await act(async () => {
      oldSynthesis.resolve(audioResult())
      await Promise.resolve()
    })
    expect(create).toHaveBeenCalledTimes(1)
    expect(play).toHaveBeenCalledTimes(1)
    expect(result.current.isSpeaking).toBe(true)
    act(() => result.current.cancel())
    await act(async () => {
      await Promise.all([oldSpeak, newSpeak])
    })
    expect(result.current.isSpeaking).toBe(false)
  })

  it("checks cancellation again after asynchronous audio buffer conversion", async () => {
    const buffer = deferred<ArrayBuffer>()
    const convert = vi.fn(() => buffer.promise)
    mocks.synthesize.mockResolvedValueOnce({
      ...audioResult(),
      buffer: { arrayBuffer: convert } as unknown as ArrayBuffer
    })
    const create = vi.spyOn(URL, "createObjectURL")
    const { result } = renderHook(() => useTTS())
    let pending!: Promise<void>
    act(() => {
      pending = result.current.speak({ utterance: "old" })
    })
    await waitFor(() => expect(convert).toHaveBeenCalled())
    act(() => result.current.cancel())
    await act(async () => {
      buffer.resolve(new ArrayBuffer(8))
      await pending
    })
    expect(create).not.toHaveBeenCalled()
  })

  it("does not start browser speech after cancellation while loading the voice", async () => {
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "browser voice",
      normalizeText: (text: string) => text,
      playbackSpeed: 1,
      supported: true
    })
    const voice = deferred<string>()
    vi.mocked(getVoice).mockReturnValueOnce(voice.promise)
    const browserSpeak = vi.fn()
    vi.stubGlobal("speechSynthesis", { speak: browserSpeak, cancel: vi.fn() })
    const { result } = renderHook(() => useTTS())
    let pending!: Promise<void>
    act(() => {
      pending = result.current.speak({ utterance: "browser voice" })
    })
    await waitFor(() => expect(getVoice).toHaveBeenCalled())
    act(() => result.current.cancel())
    await act(async () => {
      voice.resolve("voice")
      await pending
    })
    expect(browserSpeak).not.toHaveBeenCalled()
  })

  it.each(["end", "cancel"] as const)(
    "waits for browser playback to %s and ignores late callbacks",
    async (completion) => {
      vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
        provider: "browser",
        utterance: "browser voice",
        normalizeText: (text: string) => text,
        playbackSpeed: 1,
        supported: true
      })
      class Utterance {
        constructor(public text: string) {}
      }
      let utterance: SpeechSynthesisUtterance
      const browserSpeak = vi.fn((value: SpeechSynthesisUtterance) => {
        utterance = value
      })
      vi.stubGlobal("SpeechSynthesisUtterance", Utterance)
      vi.stubGlobal("speechSynthesis", {
        speak: browserSpeak,
        cancel: vi.fn(),
        getVoices: () => []
      })
      const { result } = renderHook(() => useTTS())
      const settled = vi.fn()
      let pending!: Promise<void>
      act(() => {
        pending = result.current
          .speak({ utterance: "browser voice" })
          .then(settled)
      })
      await waitFor(() => expect(browserSpeak).toHaveBeenCalledTimes(1))
      expect(settled).not.toHaveBeenCalled()
      act(() => utterance.onstart?.({} as SpeechSynthesisEvent))
      expect(result.current.isSpeaking).toBe(true)
      const staleStart = utterance.onstart
      act(() => {
        if (completion === "cancel") result.current.cancel()
        else utterance.onend?.({} as SpeechSynthesisEvent)
      })
      await act(async () => {
        await pending
      })
      expect(settled).toHaveBeenCalledTimes(1)
      act(() => staleStart?.call(utterance, {} as SpeechSynthesisEvent))
      expect(result.current.isSpeaking).toBe(false)
    }
  )

  it("lets foreground speech replace the previous owner without stale cleanup stopping it", async () => {
    mocks.runtime.id = "extension-id"
    const context = {
      provider: "browser" as const,
      utterance: "Read aloud",
      normalizeText: (s: string) => s,
      playbackSpeed: 1,
      supported: true
    }
    vi.mocked(resolveTtsProviderContext)
      .mockResolvedValueOnce(context)
      .mockResolvedValueOnce(context)
    const first = renderHook(() => useTTS())
    const next = renderHook(() => useTTS())
    let firstSpeech!: Promise<void>
    act(() => {
      firstSpeech = first.result.current.speak({ utterance: "First" })
    })
    await waitFor(() => expect(mocks.browserSpeak).toHaveBeenCalledOnce())
    mocks.browserStop.mockClear()
    let nextSpeech!: Promise<void>
    act(() => {
      nextSpeech = next.result.current.speak({ utterance: "Next" })
    })
    await waitFor(() => expect(mocks.browserSpeak).toHaveBeenCalledTimes(2))
    expect(mocks.browserStop).toHaveBeenCalledOnce()
    first.unmount()
    await firstSpeech
    expect(mocks.browserStop).toHaveBeenCalledOnce()
    next.unmount()
    await nextSpeech
    expect(mocks.browserStop).toHaveBeenCalledTimes(2)
  })

  it("stops the current browser owner after switching from audio playback", async () => {
    mocks.runtime.id = "extension-id"
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:old")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    const play = vi.spyOn(HangingAudio.prototype, "play")
    vi.stubGlobal("Audio", HangingAudio)
    const { result } = renderHook(() => useTTS({ preserveBrowserSpeech: true }))
    let audio!: Promise<void>
    act(() => {
      audio = result.current.speak({ utterance: "Clip" })
    })
    await waitFor(() => expect(play).toHaveBeenCalledOnce())
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "Browser",
      normalizeText: (s: string) => s,
      playbackSpeed: 1,
      supported: true
    })
    let browser!: Promise<void>
    act(() => {
      browser = result.current.speak({ utterance: "Browser" })
    })
    await waitFor(() => expect(mocks.browserSpeak).toHaveBeenCalledOnce())
    act(() => interruptBrowserSpeech())
    expect(mocks.browserStop).toHaveBeenCalledOnce()
    act(() => result.current.cancel())
    await Promise.all([audio, browser])
    expect(mocks.browserStop).toHaveBeenCalledOnce()
  })

  it("keeps guide speech playing when an idle message unmounts", async () => {
    const queue: string[] = []
    vi.stubGlobal("SpeechSynthesisUtterance", class {
      constructor(readonly text: string) {}
    })
    vi.stubGlobal("speechSynthesis", {
      speaking: false,
      pending: false,
      speak: (utterance: SpeechSynthesisUtterance) => queue.push(utterance.text),
      getVoices: () => [],
      cancel: () => queue.splice(0)
    })
    vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
      provider: "browser",
      utterance: "Guide",
      normalizeText: (s: string) => s,
      playbackSpeed: 1,
      supported: true
    })
    const idle = renderHook(() => useTTS())
    const guide = renderHook(() => useTTS({ preserveBrowserSpeech: true }))
    let speaking!: Promise<void>
    act(() => {
      speaking = guide.result.current.speak({ utterance: "Guide" })
    })
    await waitFor(() => expect(queue).toEqual(["Guide"]))
    idle.unmount()
    expect(queue).toEqual(["Guide"])
    guide.unmount()
    await speaking
    expect(queue).toEqual([])
  })

  it("keeps the newer foreground request playing if the first one resolves late", async () => {
    mocks.runtime.id = "extension-id"
    const slow = deferred<string>()
    vi.mocked(getVoice).mockReturnValueOnce(slow.promise)
    const context = (utterance: string) => ({
      provider: "browser" as const,
      utterance,
      normalizeText: (text: string) => text,
      playbackSpeed: 1,
      supported: true
    })
    vi.mocked(resolveTtsProviderContext)
      .mockResolvedValueOnce(context("First"))
      .mockResolvedValueOnce(context("Second"))
    const first = renderHook(() => useTTS())
    const second = renderHook(() => useTTS())
    let older!: Promise<void>
    let newer!: Promise<void>
    act(() => {
      older = first.result.current.speak({ utterance: "First" })
    })
    await waitFor(() => expect(getVoice).toHaveBeenCalledOnce())
    act(() => {
      newer = second.result.current.speak({ utterance: "Second" })
    })
    await waitFor(() => expect(mocks.browserSpeak).toHaveBeenCalledOnce())
    act(() => mocks.browserSpeak.mock.calls[0][1].onEvent({ type: "start" }))
    expect(second.result.current.isSpeaking).toBe(true)
    await act(async () => {
      slow.resolve("first")
      await slow.promise
    })
    expect(mocks.browserSpeak.mock.calls.map(([text]) => text)).toEqual(["Second"])
    expect(second.result.current.isSpeaking).toBe(true)
    expect(mocks.browserStop).not.toHaveBeenCalled()
    first.unmount()
    second.unmount()
    await Promise.all([older, newer])
  })

  it.each(["before", "after"] as const)(
    "hands off when Read Along starts %s a message request",
    async (order) => {
      const queue: string[] = []
      vi.stubGlobal("SpeechSynthesisUtterance", class {
        constructor(readonly text: string) {}
      })
      vi.stubGlobal("speechSynthesis", {
        get speaking() { return queue.length > 0 },
        get pending() { return queue.length > 1 },
        speak: (u: SpeechSynthesisUtterance) => queue.push(u.text),
        cancel: () => queue.splice(0),
        getVoices: () => []
      })
      vi.mocked(resolveTtsProviderContext).mockResolvedValueOnce({
        provider: "browser",
        utterance: "Message",
        normalizeText: (text: string) => text,
        playbackSpeed: 1,
        supported: true
      })
      const message = renderHook(() => useTTS())
      const read = () => speakBrowserUtterance(
        window.speechSynthesis,
        new SpeechSynthesisUtterance("Read along")
      )
      if (order === "before") read()
      let speech!: Promise<void>
      act(() => {
        speech = message.result.current.speak({ utterance: "Message" })
      })
      await waitFor(() => expect(queue).toContain("Message"))
      if (order === "after") act(read)
      const active = queue.slice()
      message.unmount()
      await speech
      expect(active).toEqual([order === "before" ? "Message" : "Read along"])
      expect(queue).toEqual(order === "before" ? [] : ["Read along"])
    }
  )
})
